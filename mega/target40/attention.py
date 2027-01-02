"""L2 and L3 QKV -> FlashMLA -> Wo using the same L2 selection in one device entry."""

import ctypes as ct

import torch

from .kv import PTR, TAPS, B, KVPair


class AttentionPair(KVPair):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        u, i, f, b, s = torch.uint8, torch.int32, torch.float32, torch.bfloat16, torch.int16
        specs = {
            "x": (u, 2, B, 5120),
            "xs": (s, 2, 80, B),
            "wa": (u, 2, 1792, 5120),
            "wa_sf": (s, 2, 80, 1792),
            "wb": (u, 36864 + 32768, 1280),
            "wb_sf": (s, 20 * (36864 + 32768)),
            "qw": (b, 2, 1280),
            "kw": (b, 2, 512),
            "qkv": (b, B, 1792),
            "qa": (u, B, 1280),
            "qa_sf": (s, 20, B),
            "q_out": (b, B, 36864),
            "pos": (i, B),
            "rotation": (f, B, 64),
            "sw_ids": (i, 2, B, 128),
            "sink": (f, 2, 64),
            "lse": (f, B, 64),
            "context": (u, B, 8, 4096),
            "context_sf": (s, 8, 64, B),
            "tmp": (u, B, 1024),
            "wv": (u, 2, 8, 1024, 4096),
            "wv_sf": (s, 2, 8, 64, 1024),
            "o": (u, 2, 5120, 8192),
            "o_sf": (s, 2, 128, 5120),
            "mid": (u, B, 8192),
            "mid_sf": (s, 128, B),
            "out": (b, 2, B, 5120),
            "c2_x": (b, B, 5120),
            "c2_weight": (b, 1056, 5120),
            "projected": (f, B, 1056),
        }
        self.z = {k: torch.empty(shape, dtype=dt, device=self.device) for k, (dt, *shape) in specs.items()}
        self.zaddr = tuple(x.data_ptr() for x in self.z.values())
        self.zt = (ct.c_uint64 * len(self.zaddr))(*self.zaddr)
        if not self.on_cpu:
            self.lib.mega_attention_pair.argtypes = [
                PTR,
                ct.c_uint,
                ct.c_void_p,
                *([ct.c_uint] * 5),
                PTR,
                ct.c_uint,
                ct.c_void_p,
            ]

    def launch(self):
        if self.data["logits"].numel() != B * self.stride:
            raise ValueError("materialized scores required for attention diagnostics")
        if not self.ready or self.on_cpu:
            raise RuntimeError("configure the NPU attention pair before launch")
        if self.addresses != tuple(x.data_ptr() for x in self.data.values()) or self.zaddr != tuple(
            x.data_ptr() for x in self.z.values()
        ):
            raise ValueError("pointer table changed")
        stream = torch.npu.current_stream(self.device).npu_stream
        rc = self.lib.mega_attention_pair(
            self.host, len(self.host), self.mirror.data_ptr(), *self.args, self.zt, len(self.zt), stream
        )
        if rc:
            raise RuntimeError(f"mega_attention_pair failed {rc}")
        return {**{k: self.data[k] for k in TAPS}, "attn2": self.z["out"][0], "attn3": self.z["out"][1]}


class AttentionV7(AttentionPair):
    """Lean control (full logits) or online Top512. No synthetic consumer taps."""

    def __init__(self, *, online=True, reserve_scores=False, **kwargs):
        super().__init__(_compact=online and not reserve_scores, **kwargs)
        self.online = online
        self.partial = torch.empty(192, 520, device=self.device, dtype=torch.int64) if online else None
        if not self.on_cpu:
            self.lib.mega_attention_v7.argtypes = [
                *self.lib.mega_attention_pair.argtypes[:-1],
                ct.c_void_p,
                ct.c_uint,
                ct.c_void_p,
            ]

    def launch(self):
        if not self.ready or self.on_cpu:
            raise RuntimeError("configure B64 NPU decode metadata first")
        if self.addresses != tuple(x.data_ptr() for x in self.data.values()) or self.zaddr != tuple(
            x.data_ptr() for x in self.z.values()
        ):
            raise ValueError("pointer table changed")
        if not self.online and self.data["logits"].numel() != B * self.stride:
            raise ValueError("full-score ablation requires reserve_scores=True")
        partial = self.partial
        if self.online and (
            partial is None
            or partial.device != self.device
            or not partial.is_contiguous()
            or partial.nbytes != 798720
        ):
            raise ValueError("invalid online scratch")
        stream = torch.npu.current_stream(self.device).npu_stream
        rc = self.lib.mega_attention_v7(
            self.host,
            len(self.host),
            self.mirror.data_ptr(),
            *self.args,
            self.zt,
            len(self.zt),
            partial.data_ptr() if self.online else None,
            partial.nbytes if self.online else 0,
            stream,
        )
        if rc:
            raise RuntimeError(f"mega_attention_v7 failed {rc}")
        return {"topk2": self.data["topk2"], "attn2": self.z["out"][0], "attn3": self.z["out"][1]}
