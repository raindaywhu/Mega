"""CPU-only exercise of the real admission, advance, finish and comparison paths."""

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from mega.target40.backbone import BANKS, ENGRAM, EXT, Backbone40, EngramWindow, cached_rows
from rsi.test.test_advance_check import snapshot
from rsi.test.test_v12 import bundle
from tools import mega_advance_replay as live


@pytest.fixture(scope="module")
def steps():
    cases = [snapshot(i) for i in range(2)]
    for i, data in enumerate(cases):
        data["inputs"].update(
            embedding=torch.full((64, 5120), i, dtype=torch.bfloat16),
            rotation=[torch.full((64, 64), float(i))] * 40,
            rope={k: torch.full((64, 64), float(i)) for k in BANKS},
            final_weight=torch.ones(5120, dtype=torch.bfloat16),
        )
        # Reduced activation widths. Cache rows, route counts and IDs retain real dimensions.
        data["expected"].update(
            result=torch.full((64, 4), i + 1, dtype=torch.bfloat16),
            wo=torch.ones(40, 64, 4),
            moe=torch.ones(40, 64, 4),
            residual=torch.ones(40, 64, 4, 4),
            used=torch.ones(8, 64, dtype=torch.int32),
            mapped=torch.ones(8, 64, 512, dtype=torch.int32),
            topk2=torch.ones(8, 64, 512, dtype=torch.int32),
        )
    return cases


def digest(data):
    return hashlib.sha256(
        bytes(data["expected"]["result"].view(torch.uint8).flatten().tolist())
    ).hexdigest()


def cpu_model(steps, monkeypatch, window=True):
    first = steps[0]
    m = live.CapturedPair.__new__(live.CapturedPair)
    m.device = torch.device("cpu")
    m.window, m.paired, m.pages, m._split_key = window, True, 3, None
    m.base = SimpleNamespace(on_cpu=True, z=dict(pos=torch.empty(64), sw_ids=torch.empty(1, 64, 128)))
    m.init, m.rotations = [torch.empty(64, 4, 5120, dtype=torch.bfloat16)], torch.empty(40, 64, 64)
    m.t = dict(owners=torch.empty(64), swa_idx=torch.empty(1, 64))
    m.ext = {
        k: torch.empty(s[1:], dtype=s[0])
        for k, s in EXT.items()
        if k in ("history", "mask", "token", "error", "splits")
    }
    m.ext["result"] = torch.empty_like(first["expected"]["result"])
    m.taps = {
        k: torch.empty_like(first["expected"][k])
        for k in ("wo", "moe", "residual", "used", "mapped", "topk2", "route_ids", "route_weights")
    }
    m.stats = torch.empty_like(first["expected"]["stats"])
    m.swa = [torch.empty_like(first["swa"][0])] * 39 + [torch.empty_like(first["swa"][39])]
    m.banks = {
        layer: dict(
            {k: torch.empty_like(x) for k, x in b.items()},
            pages=torch.empty(64, 3),
            length=torch.empty(64),
            append=torch.empty(64),
            partition=torch.empty(33, 2),
            rope=torch.empty(64, 64),
        )
        for layer, b in first["banks"].items()
    }
    m.calls = []

    def prepare(self, *, layers, roots, final_weight, **kwargs):
        assert not self.calls
        self.calls.append("pack")
        self._inputs(**kwargs)
        self.windows, self._tables = {}, {}
        for layer in ENGRAM:
            table = layers[layer]["engram"]
            args = kwargs["token"], kwargs["history"], kwargs["mask"]
            if window:
                w = self.windows[layer] = EngramWindow(table)
                cache = w.load(*args, self.device)
            else:
                cache = cached_rows(*args, table, self.device)
            self._tables[layer] = (table, cache)
        self.ready = True

    def launch():
        step = m.calls.count("launch")
        assert m.ready and step < 2
        m.calls.append("launch")
        src, ref = steps[step]["inputs"], steps[step]["expected"]
        assert torch.equal(m._position, src["position"])
        assert torch.equal(m.ext["history"], src["history"])
        assert torch.equal(m.init[0][:, 0], src["embedding"])
        assert torch.equal(m.rotations, torch.stack(src["rotation"]))
        for k, b in m.banks.items():
            assert torch.equal(b["rope"], src["rope"][k])
        for layer in ENGRAM:
            table = src["layers"][layer]["engram"]
            cache = m._tables[layer][1]
            if window:
                w = m.windows[layer]
                assert torch.equal(w.ids, table["ids"])
                if step:
                    assert w.hits > 0 and w.fetched > 0
                codes = cache["codes"][: len(w.ids)]
            else:
                _, slots, _ = live.audit.admission(src["token"], src["history"], src["mask"], table)
                codes = cache["codes"][slots]
            assert torch.equal(codes, table["codes"].view(torch.int8))
        # This byte is not in the successor snapshot. Restoring it would erase the marker.
        if not step:
            m.swa[39][0, 3 * 528] = 77
        else:
            assert m.swa[39][0, 3 * 528] == 77
        for k, dst in m.taps.items():
            dst.copy_(ref[k])
        m.ext["result"].copy_(ref["result"])
        m.ext["error"].zero_()
        m.ext["history"].copy_(m._next_history)
        m.stats.copy_(ref["stats"])
        m.ready, m._pending = False, True

    monkeypatch.setattr(Backbone40, "prepare", prepare)
    m.launch = launch
    return m


@pytest.mark.parametrize("window", [True, False])
def test_one_pack_two_forwards(steps, monkeypatch, window):
    m = cpu_model(steps, monkeypatch, window)
    votes = []
    reports = live.replay(m, [], *steps, digest(steps[0]), lambda: None, lambda ok: votes.append(ok) or ok)
    assert m.calls == ["pack", "launch", "launch"] and votes == [True] * 4
    assert [r["output_sha256"] for r in reports] == [digest(x) for x in steps]
    assert all(r["routes_checked"] and r["cache_rows_checked"] and len(r["layers"]) == 40 for r in reports)


def test_group_stops_at_first_bad_rank():
    # One shared vote, no NPU or distributed runtime. Each peer executes the same guard.
    votes = [None] * 8
    barrier = threading.Barrier(8, timeout=5)

    def finish(rank):
        def agree(ok):
            votes[rank] = ok
            barrier.wait()
            return all(votes)

        with pytest.raises((AssertionError, RuntimeError), match="checksum|peer rejected"):
            with live.consensus(agree, "step 0"):
                if rank == 7:
                    raise AssertionError("checksum")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(finish, range(8)))
    assert votes == [True] * 7 + [False]


def test_successor_preflight_binds_the_first_capture(steps, monkeypatch):
    a, b = steps
    ref = dict(provenance=live.bench.identity(a), pages=a["pages"])
    monkeypatch.setattr(live.bench, "POD", [(torch.int8, 4)])
    monkeypatch.setattr(live.golden, "case", lambda i, rank: steps[i])
    assert live.audit.check_pair(0, 1, reference=ref)["ranks"] == 8
    with pytest.raises(live.audit.Mismatch, match="different input"):
        live.audit.check_pair(0, 1, reference=dict(ref, provenance=live.bench.identity(b)))
    monkeypatch.setitem(b["expected"], "residual", b["expected"]["residual"][:39])
    with pytest.raises(live.audit.Mismatch, match="invalid snapshot"):
        live.audit.check_pair(0, 1, reference=ref)


def test_second_step_must_check_ordered_routes(steps, monkeypatch):
    m = cpu_model(steps, monkeypatch)
    launch = m.launch

    def corrupt():
        launch()
        if m.calls.count("launch") == 2:
            ids = m.taps["route_ids"][39, :2]
            ids.copy_(ids.flip(0))

    m.launch = corrupt
    votes = []
    with pytest.raises(AssertionError, match="L39 route_ids"):
        live.replay(m, [], *steps, digest(steps[0]), lambda: None, lambda ok: votes.append(ok) or ok)
    assert votes == [True, True, True, False]


@pytest.mark.parametrize("cause", ["peer", "local", "runtime"])
def test_no_next_launch_after_failure(steps, monkeypatch, cause):
    m = cpu_model(steps, monkeypatch)
    votes = []

    def agree(ok):
        votes.append(ok)
        return ok and not (cause == "peer" and len(votes) == 2)

    def sync():
        if cause == "runtime" and "launch" in m.calls:
            raise RuntimeError("runtime failure")

    expected = "0" * 64 if cause == "local" else digest(steps[0])
    with pytest.raises((AssertionError, RuntimeError), match="peer rejected|T differs|runtime failure"):
        live.replay(m, [], *steps, expected, sync, agree)
    assert m.calls == ["pack", "launch"]
    assert votes == {"peer": [True, True], "local": [True, False], "runtime": [True]}[cause]


def test_revalidate_both_ep8_groups(tmp_path, steps, monkeypatch):
    ref = live.bench.validate("ep8", bundle(tmp_path / "smoke", "pipe"), "b" * 64)
    ref.update(provenance=live.bench.identity(steps[0]), evidence="pinned")
    monkeypatch.setattr(live.bench, "digest", lambda _: "pod")
    following = live.bench.identity(steps[1])
    m = cpu_model(steps, monkeypatch)
    cases = live.replay(m, [], *steps, digest(steps[0]), lambda: None, lambda ok: ok)
    for rank in range(8):
        row = dict(
            rank=rank,
            run=tmp_path.name,
            binary=ref["binary"],
            pod="pod",
            capture=True,
            evidence="pinned",
            following=following,
            cases=cases,
        )
        (tmp_path / f"rank{rank}.json").write_text(json.dumps(row))

    def summary():
        return live.summarize(ref, [digest(steps[0])] * 8, following, tmp_path)

    result = summary()
    assert result["status"] == "ADVANCE_REFERENCE_MATCH" and not result["service_verified"]
    assert result["max_final_relative_l2"] == [0, 0]
    last = tmp_path / "rank7.json"
    row["cases"][1]["routes"][39] -= 1
    last.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="3072"):
        summary()
    last.unlink()
    with pytest.raises(FileNotFoundError):
        summary()
