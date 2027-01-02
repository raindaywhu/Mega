"""Consecutive v8 fixtures, with nonidentity page maps and independent writes."""

import sys

import pytest
import torch

from mega.target40.backbone import BANKS, C2, ENGRAM, admission
from tools import mega_advance_check as audit
from tools import mega_weight_step as bench


def snapshot(step):
    # The only shortened weight is the POD fixture. No model is instantiated.
    src = dict(
        position=torch.tensor([0, 1, 30, 31, 62, 63, 126, 127] * 8, dtype=torch.int32) + step,
        token=torch.arange(64, dtype=torch.int32) * (step + 1),
        mask=torch.zeros(64, dtype=torch.int32),
        history=torch.zeros(64, 3, dtype=torch.int32),
        pages={k: (torch.arange(192, dtype=torch.int32).view(64, 3) * 5 + k) % 192 for k in BANKS},
        layers=[dict(pod=[torch.zeros(4, dtype=torch.int8)]) for _ in range(40)],
    )
    if step:
        src["history"][:, 0] = torch.arange(64)
    for layer in ENGRAM:
        t = dict(
            factors=torch.tensor([1, 3, 5, 7]),
            moduli=torch.full((24,), 257, dtype=torch.int32),
            origins=torch.arange(24, dtype=torch.int32) * 257,
        )
        _, _, ids = admission(src["token"], src["history"], src["mask"], t)
        codes = (ids % 64).to(torch.int8)[:, None].repeat(1, 256)
        if layer == 14:
            codes = codes.view(torch.float8_e4m3fn)
            scales = torch.full((len(ids), 4), 0x7F7F, dtype=torch.int16)
            t["projection_sf"] = torch.zeros(1, dtype=torch.int16)
        else:
            scales = torch.ones(len(ids), 8)
        src["layers"][layer]["engram"] = dict(t, ids=ids, codes=codes, scales=scales)
    banks = {}
    for k in BANKS:
        banks[k] = dict(
            long=torch.zeros(192, 64 * 288, dtype=torch.uint8),
            index=torch.zeros(192, 4352, dtype=torch.uint8),
        )
        if k in C2:
            banks[k]["ring"] = torch.zeros(64, 32, 2, 512)
    ref = {k: torch.zeros(s[1:], dtype=s[0]) for k, s in audit.golden.CACHE_SPEC.items()}
    ref.update(
        route_ids=torch.arange(384).view(1, 64, 6).repeat(40, 1, 1),
        route_weights=torch.ones(40, 64, 6) / 6,
        stats=torch.full((40, 48), 8, dtype=torch.int32),
    )
    return dict(
        format="mega-v8",
        rank=0,
        checkpoint="w",
        reference="r",
        case_id=str(step),
        pages=3,
        inputs=src,
        expected=ref,
        banks=banks,
        swa=[torch.zeros(64, 128 * 528, dtype=torch.uint8)] * 39
        + [torch.zeros(64, 128 * 528, dtype=torch.uint8)],
    )


@pytest.fixture(scope="module")
def pair():
    a, b = snapshot(0), snapshot(1)
    ref = a["expected"]
    pages = a["inputs"]["pages"]
    b["swa"][39][7, 128 * 528 - 1] = ref["swa_step"][39, 7, -1] = 21
    b["banks"][14]["ring"][6, 30, 1, 0] = ref["ring_step"][2, 6, 1, 0] = -0.0
    b["banks"][8]["long"][pages[8][7, 0], 63 * 288] = ref["long_step"][1, 7, 0] = 7
    b["banks"][20]["index"][pages[20][7, 1], 4351] = ref["index_step"][3, 7, 67] = 9
    # Even position 126 has no compressed append. Unused bytes are not evidence.
    b["banks"][2]["long"][pages[2][6, 0], 63 * 288] = 71
    return a, b


def test_ep8_pair(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "POD", [(torch.int8, 4)])
    for i, data in enumerate(pair):
        folder = tmp_path / str(i)
        folder.mkdir()
        torch.save(data, folder / "rank0.pt")
    loaded = [audit.golden.case(tmp_path / str(i), 0) for i in range(2)]
    monkeypatch.setattr(audit.golden, "case", lambda i, rank: dict(loaded[i], rank=rank))
    result = audit.check_pair(0, 1)
    assert result["status"] == "ADVANCE_INPUT_CHECK_ONLY"
    assert result["coverage"] == dict(c2_append=256, ring_wrap=192, l20_page_change=128, swa_wrap=64)
    loaded[1]["expected"]["stats"][39, 47] -= 1
    with pytest.raises(audit.Mismatch, match="step 1 EP8 histogram"):
        audit.check_pair(0, 1)


@pytest.mark.parametrize("case", ["position", "history", "page map", "source", "repeated step"])
def test_fixed_sessions_only(pair, case):
    a, b = pair
    src = dict(b["inputs"])
    second = dict(b, inputs=src)
    if case == "page map":
        src["pages"] = {**src["pages"], 14: src["pages"][14].roll(1, 0)}
    elif case == "source":
        second["checkpoint"] = "changed"
    elif case == "repeated step":
        second["case_id"] = a["case_id"]
    else:
        src[case] = src[case] + 1
    with pytest.raises(audit.Mismatch, match=case):
        audit.transition(a, second)


@pytest.mark.parametrize(
    "field,idx,reason",
    [
        ("swa_step", (39, 7, -1), "L39 swa"),
        ("long_step", (1, 7, 0), "L8 long"),
        ("index_step", (3, 7, 67), "L20 index"),
        ("ring_step", (2, 6, 1, 0), "L14 ring"),
    ],
)
def test_reject_torn_cache(pair, field, idx, reason):
    a, b = pair
    ref = dict(a["expected"])
    ref[field] = ref[field].clone()
    ref[field][idx] = 0
    with pytest.raises(audit.Mismatch, match=reason):
        audit.transition(dict(a, expected=ref), b)


def test_t_reads_old_page_at_wrap(pair):
    a, b = pair
    pages = b["inputs"]["pages"][20][7]
    index = b["banks"][20]["index"].clone()
    # At 127 -> 128, the next input must still contain T's write on logical page 1.
    index[pages[2], 4099] = index[pages[1], 4351]
    index[pages[1], 4351] = 0
    banks = {**b["banks"], 20: dict(b["banks"][20], index=index)}
    with pytest.raises(audit.Mismatch, match="L20 index_step"):
        audit.transition(a, dict(b, banks=banks))


@pytest.mark.parametrize("layer", [1, 14])
def test_mask_all_and_restart(pair, layer):
    a, b = (item["inputs"] for item in pair)
    layers = list(a["layers"])
    t = dict(layers[layer]["engram"])
    for field in ("ids", "codes", "scales"):
        t[field] = t[field][:0]
    layers[layer] = dict(engram=t)
    masked = dict(a, layers=layers, mask=torch.ones_like(a["mask"]))
    audit.engram(masked, b, layer)
    audit.engram(b, masked, layer)


def test_rank_from_another_step(pair, monkeypatch):
    monkeypatch.setattr(bench, "POD", [(torch.int8, 4)])
    monkeypatch.setattr(
        audit.golden,
        "case",
        lambda i, rank: dict(pair[i], case_id="other") if (i, rank) == (1, 1) else pair[i],
    )
    with pytest.raises(audit.Mismatch, match="rank 1 mixed EP8 inputs"):
        audit.check_pair(0, 1)


@pytest.mark.parametrize("layer,field", [(1, "scales"), (14, "codes")])
def test_stale_cached_engram_row(pair, layer, field):
    a, b = (item["inputs"] for item in pair)
    layers = list(b["layers"])
    t = dict(layers[layer]["engram"])
    t[field] = t[field].clone()
    if field == "codes":
        t[field].view(torch.uint8)[0, 0] = 3
    else:
        t[field][0, 0] = 2.0
    layers[layer] = dict(engram=t)
    with pytest.raises(audit.Mismatch, match="Engram carry"):
        audit.engram(a, dict(b, layers=layers), layer)


def test_missing_rank_redacts_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["audit", str(tmp_path / "local-only"), "next"])
    with pytest.raises(SystemExit) as error:
        audit.main()
    assert error.value.code == 2
    assert capsys.readouterr().err == "Invalid handoff: rank 0 invalid snapshot\n"
