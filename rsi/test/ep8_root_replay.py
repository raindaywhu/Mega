"""Pass asymmetric mock peer windows through the real host packer and decode40 stage spies."""

import ctypes as ct
from types import SimpleNamespace

import pytest
import torch

from mega.check_backbone import fixture
from mega.target40.backbone import POD, Backbone40
from rsi.check_ep8_counts import audit


def _root(rank, index):
    # Distinct signed peer deltas per root, including the same local zero.
    # Addresses are synthetic. Neither the packer nor the spies dereference them.
    peers = [((8 + 8 * index + (3 * peer + rank) % 8) << 30) + 128 * index * peer for peer in range(8)]
    base = peers[rank]
    buf = SimpleNamespace(
        buffer=SimpleNamespace(
            data_ptr=lambda: base, nbytes=299892736, device=torch.device("cpu"), is_contiguous=lambda: True
        ),
        handle=SimpleNamespace(buffer_ptrs=peers),
    )
    return buf, torch.tensor([p - base for p in peers], dtype=torch.int64)


def replay_roots(path, *, window):
    # Reuse shape-only weights. No router math is executed by these spies.
    args = None
    for rank in range(8):
        model = Backbone40(pages=9, device=torch.device("cpu"), rank=rank, library=path, window=window)
        lib = model.lib
        ptr, num = ct.c_void_p, ct.c_uint
        lib.replay40.argtypes = [ptr, num, num, ptr, num, ptr]
        lib.replay40.restype = None
        roots = [_root(rank, i) for i in range(40)]
        if args is None:
            pod = [torch.empty(shape, dtype=dt) for dt, *shape in POD]
            args = fixture(model, roots, pod, populate=False)
        for count in (2, 40):
            args["roots"] = roots[:count]
            model.prepare(**args)
            assert audit(model) == dict(
                roots=count, peer_deltas=8 * count, records=40, all_roots_aligned_128=True
            )
            data, records = model.rows, model.records
            lib.replay40(
                data.data_ptr(),
                data.shape[1],
                rank,
                records.data_ptr(),
                records.nbytes,
                model.base.partial.data_ptr(),
            )
            # Keep the correct base, rank and self offset. Substitute only
            # the other root's delta pointer in the last layer, then repack.
            bad = data.clone()
            delta = 54 + 30 + 1
            bad[-1, delta] = bad[0, delta]
            assert (
                lib.mega_pack40(
                    bad.data_ptr(),
                    bad.shape[1],
                    rank,
                    model.pages,
                    model.stride,
                    records.data_ptr(),
                    records.nbytes,
                )
                == 0
            )
            with pytest.raises(ValueError, match="SymBuffer"):
                audit(model)
