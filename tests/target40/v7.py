"""Single-rank B64 A/B. Full v6 consumer diagnostics remain independently mandatory."""

import json
import runpy
import sys
from pathlib import Path

import torch

from mega.target40.attention import AttentionV7
from rsi.l2_l3 import CASES, REL_L2

driver = runpy.run_path(str(Path(__file__).with_name("l2_l3_attn.py")))


def compare(device, seed=804, library=None):
    control = {}
    report = {}
    for online in (False, True):
        pair = AttentionV7(reserve_scores=True, online=online, device=device, library=library)
        peak = 0.0
        names = []
        for name, actual, expected in driver["trials"](pair, seed):
            names.append(name)
            got = {k: v.cpu().clone() for k, v in actual.items()}
            if set(got) != set(expected) or not torch.equal(got["topk2"], expected["topk2"]):
                raise AssertionError(f"{name} incorrect logical IDs")
            for key in ("attn2", "attn3"):
                ref = expected[key].float()
                err = (got[key].float() - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-8)
                if not torch.isfinite(err).all() or err.max() > REL_L2:
                    raise AssertionError(f"{name} incorrect {key} {err.max()}")
                peak = max(peak, float(err.max()))
            if not online:
                control[name] = got
            elif any(not torch.equal(v, control[name][k]) for k, v in got.items()):
                raise AssertionError(f"{name} online differs from full-score control")
        assert tuple(names) == CASES
        report["online" if online else "lean"] = peak
        del pair
    for key in control["base"]:
        if not torch.equal(control["base"][key], control["restore"][key]):
            raise AssertionError(f"stale {key}")
        if torch.equal(control["base"][key], control["changed_l2"][key]):
            raise AssertionError(f"insensitive {key}")
    return dict(cases=8, peak=report, negative_control=True, evidence=dict(stage="v7"))


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    rank = int(sys.argv[1])
    torch.npu.set_device(rank)
    print("DEV_RESULT=" + json.dumps(compare(f"npu:{rank}")))
