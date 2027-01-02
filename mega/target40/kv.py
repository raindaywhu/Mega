"""One mixed launch for C2 publication and consumer readback. One token per request."""

import ctypes as ct
from pathlib import Path

import torch

B = 64
EPS = 1e-6
TAPS = ("topk2", "topk3_read", "kv2", "kv3_read", "window2", "window3")
PTR = ct.POINTER(ct.c_uint64)


def score_partition(length):
    """Static contiguous work cuts in DeepGEMM (request, KV offset) coordinates.

    One request per token, 512 compressed rows per split. Cuts may be
    inside long requests. Empty teams have equal adjacent descriptors.
    """
    from bisect import bisect_right
    from itertools import accumulate

    prefix = list(accumulate(((n + 511) // 512 for n in length.tolist()), initial=0))
    total = prefix[-1]
    cuts = [(0, 0)]
    for team in range(1, 32):
        block = (total * team + 31) // 32
        request = bisect_right(prefix, block) - 1
        cuts.append((request, 512 * (block - prefix[request])))
    return torch.tensor([*cuts, (B, 0)], dtype=torch.int32)


class KVPair:
    """Own all pointers through stream completion. No allocation inside launch."""

    def __init__(self, pages=10, *, device="cpu", library=None, padding=(128, 64, 256), _compact=False):
        if not 0 < pages <= 8192 or len(padding) != 3 or any(p < 0 or p % 32 for p in padding):
            raise ValueError("invalid page count or pitch padding")
        self.device = torch.device(device)
        self.pages = pages
        self.pitch, self.ipitch, self.wpitch = (
            n + p for n, p in zip((64 * 288, 64 * 68, 128 * 528), padding, strict=True)
        )
        self.stride = (pages * 64 + 255) // 256 * 256
        self.args = (pages, self.pitch, self.ipitch, self.wpitch, self.stride)
        self.on_cpu = self.device.type == "cpu"
        if not self.on_cpu and self.device.type != "npu":
            raise ValueError("expected CPU or NPU")
        self.lib = ct.CDLL(
            str(Path(library or ("build/kv_pair.so" if self.on_cpu else "build/target40.so")).resolve())
        )
        u, i, f, b = torch.uint8, torch.int32, torch.float32, torch.bfloat16
        specs = {
            "proj": (f, B, 2, 512),
            "ring": (f, B, 32, 2, 512),
            "norm": (b, 512),
            "wk": (b, 128, 512),
            "knorm": (b, 128),
            "rope": (f, B, 64),
            "window": (b, 2, B, 512),
            "length": (i, B),
            "append": (i, B),
            "pages": (i, B, pages),
            "swa_idx": (i, 2, B),
            "q": (u, B, 32, 64),
            "qsf": (torch.int16, 2, B, 32),
            "weight": (b, B, 32),
            "owners": (i, B),
            "partition": (i, 33, 2),
            "long": (u, B * pages, self.pitch),
            "index": (u, B * pages, self.ipitch),
            "swa": (u, 2 * B, self.wpitch),
            "logits": (b, 16) if _compact else (b, B, self.stride),
            "topk2": (i, B, 512),
            "mapped": (i, B, 512),
            "topk3_read": (i, B, 512),
            **{name: (b, B, 512) for name in TAPS[2:]},
            "used": (i, B),
        }
        self.data = {
            name: torch.empty(shape, dtype=dt, device=self.device) for name, (dt, *shape) in specs.items()
        }
        self.addresses = tuple(x.data_ptr() for x in self.data.values())
        if any(addr % 32 for addr in self.addresses):
            raise ValueError("unaligned tensor")
        self.host = (ct.c_uint64 * len(specs))(*self.addresses)
        self.mirror = torch.tensor(self.addresses, device=self.device, dtype=torch.int64)
        self.ready = False
        if self.on_cpu:
            self.lib.host_pair.argtypes = [PTR, *([ct.c_uint] * 5), ct.c_float]
            self.lib.host_pair.restype = None
            self.lib.host_sort.argtypes = [PTR, ct.c_uint, ct.c_uint, ct.c_uint]
            self.lib.host_sort.restype = None
            self.lib.host_consume.argtypes = [PTR, ct.c_uint, ct.c_uint, ct.c_uint]
            self.lib.host_consume.restype = None
        else:
            self.lib.mega_kv_pair.argtypes = [
                PTR,
                ct.c_uint,
                ct.c_void_p,
                *([ct.c_uint] * 5),
                ct.c_float,
                ct.c_void_p,
            ]

    def configure(self, length, append, pages, swa_idx):
        self.ready = False
        for key, x in dict(length=length, append=append, pages=pages, swa_idx=swa_idx).items():
            if x.device.type != "cpu" or x.dtype != torch.int32 or x.shape != self.data[key].shape:
                raise ValueError(f"expected matching CPU int32 {key}")
        if (
            not ((append == 0) | (append == 1)).all()
            or (length < append).any()
            or (length > self.pages * 64).any()
        ):
            raise ValueError("invalid C2 visibility")
        # This specialization requires unique physical pages. Shared read-only
        # prefix layouts require copy-on-write validation for the last page.
        if pages.min() < 0 or pages.max() >= pages.numel() or pages.unique().numel() != pages.numel():
            raise ValueError("invalid or shared page")
        if not torch.equal(swa_idx // 128, torch.arange(2 * B).reshape(2, B)):
            raise ValueError("independent window pages required")
        owners = torch.arange(B, dtype=torch.int32)
        partition = score_partition(length)
        for k, x in dict(
            length=length, append=append, pages=pages, swa_idx=swa_idx, owners=owners, partition=partition
        ).items():
            self.data[k].copy_(x)
        self.ready = True

    def launch(self, eps=EPS):
        if self.data["logits"].numel() != B * self.stride:
            raise ValueError("materialized scores required for KV diagnostics")
        if not self.ready or not 0 < eps <= 1:
            raise ValueError("configure validated metadata first")
        if self.addresses != tuple(x.data_ptr() for x in self.data.values()):
            raise ValueError("pointer table changed")
        if self.on_cpu:
            self.lib.host_pair(self.host, *self.args, eps)
        else:
            stream = torch.npu.current_stream(self.device).npu_stream
            rc = self.lib.mega_kv_pair(
                self.host, len(self.host), self.mirror.data_ptr(), *self.args, eps, stream
            )
            if rc:
                raise RuntimeError(f"mega_kv_pair failed {rc}")
        return {k: self.data[k] for k in TAPS}
