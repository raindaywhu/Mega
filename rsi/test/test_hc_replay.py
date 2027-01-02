"""Known-answer target-state replay. No saved user data or NPU runtime."""

import json
import sys

import pytest
import torch

from mega.target40.backbone import BF, I32
from tools import mega_hc_replay as hc


def engram(packed):
    # A single repeated row. Project the first feature to 2 in every V channel.
    # K=0 yields a gate near 1/2, hence a BF16 increment of 1 in active rows.
    w = torch.zeros(25600, 6144, dtype=torch.uint8 if packed else BF)
    w[20480:, 0] = 56 if packed else 2  # 0x38 is E4M3FN +1
    t = dict(
        factors=torch.tensor([1, 3, 5, 7]),
        origins=torch.zeros(24, dtype=I32),
        moduli=torch.ones(24, dtype=I32),
        ids=torch.tensor([0]),
        codes=torch.ones(1, 256, dtype=torch.int8),
        scales=torch.ones(1, 8),
        projection=w,
        qk=torch.ones(4, 5120),
    )
    if packed:
        t.update(
            codes=t["codes"].to(torch.float8_e4m3fn),
            scales=torch.full((1, 8), 126, dtype=torch.uint8).view(torch.int16),
            projection=w.view(torch.float8_e4m3fn),
            projection_sf=torch.full((96, 25600), 0x8181 - 65536, dtype=torch.int16),
        )
    return t


def known_answer():
    # Zero mixing logits give post=1 and a uniform residual mixer. Four
    # identical streams survive each update. Wo and the previous MoE cancel.
    weights = dict(
        fn=torch.zeros(24, 20480),
        scales=torch.ones(3),
        bases=torch.zeros(24),
        gamma=torch.ones(5120, dtype=BF),
    )
    w = dict(
        attention=weights,
        ffn=weights,
        router=torch.zeros(384, 5120, dtype=BF),
        bias=torch.arange(384, dtype=torch.float32),
    )
    layers = [w] * 40
    layers[1] = dict(w, engram=engram(False))
    layers[14] = dict(w, engram=engram(True))
    initial = torch.ones(64, 5120, dtype=BF)
    initial[:, :2560] = 2
    mask = (torch.arange(64) % 3 == 0).int()
    src = dict(
        embedding=initial,
        mask=mask,
        token=torch.arange(64, dtype=I32),
        history=torch.arange(192, dtype=I32).reshape(64, 3),
        final_weight=torch.ones(5120, dtype=BF),
        layers=layers,
    )
    answer = initial.clone()
    residual = torch.empty(40, 64, 4, 5120, dtype=BF)
    attn = torch.empty(40, 64, 5120, dtype=BF)
    for layer in range(40):
        if layer in (1, 14):
            answer[mask == 0] += 1
        mixed = answer.float() * (2 if layer else 1)
        attn[layer] = mixed * torch.rsqrt(mixed.square().mean(1, keepdim=True) + 1e-6)
        residual[layer] = (answer + 1)[:, None]
    final = answer.float() * torch.rsqrt(answer.float().square().mean(1, keepdim=True) + 1e-6)
    ref = dict(
        hc_attn_input=attn,
        wo=torch.ones(40, 64, 5120, dtype=BF),
        moe=torch.full((40, 64, 5120), -1, dtype=BF),
        residual=residual,
        route_ids=torch.arange(383, 377, -1).repeat(40, 64, 1),
        route_weights=torch.full((40, 64, 6), 0.25),
        result=final.bfloat16(),
    )
    return dict(inputs=src, expected=ref)


def test_full_numeric_chain_and_corruption():
    data = known_answer()
    report = hc.replay(data)
    assert report["residual"] == report["result"] == 0
    assert report["route_weights"] < 1e-6
    assert report["hc_attn_input"] < 0.01
    ref = data["expected"]
    ref["hc_attn_input"][1, 3].zero_()
    with pytest.raises(hc.Drift) as drift:
        hc.replay(data)
    assert drift.value.args == (1, "hc_attn_input")
    del ref["hc_attn_input"]  # Original mega-v8 snapshots have no QKV tap.
    ref["moe"][39, 0].zero_()
    with pytest.raises(hc.Drift) as drift:
        hc.replay(data)
    assert drift.value.args == (39, "result")
    ref["moe"][39, 0].fill_(-1)
    ref["moe"][0, 0].zero_()
    with pytest.raises(hc.Drift) as drift:
        hc.replay(data)
    assert drift.value.args == (1, "residual")
    ref["moe"][0, 0].fill_(-1)
    ref["route_ids"][0, 2] = ref["route_ids"][0, 2].flip(0)
    with pytest.raises(hc.Drift) as drift:
        hc.replay(data)
    assert drift.value.args == (0, "route_ids")


def test_mx_pair_order_and_channel_tail():
    x = torch.ones(2, 64)
    x[1, 32:] = 0
    w = torch.ones(513, 64).to(torch.float8_e4m3fn)
    raw = torch.tensor([126, 128], dtype=torch.uint8).repeat(513, 1)
    raw[-1] = raw[-1].flip(0)
    result = hc.project(x, w, raw.view(torch.int16).T)
    assert result[0].eq(80).all() and result[1, :-1].eq(16).all() and result[1, -1] == 64
    raw[0, 1] = 255
    with pytest.raises(ValueError):
        hc.project(x, w, raw.view(torch.int16).T)


def test_group_and_private_errors(monkeypatch, capsys):
    def load(_, rank):
        return dict(
            checkpoint="private", reference="secret", case_id="not-shared", pages=1, rank=rank, expected={}
        )

    def inspect(data, counts):
        counts.add_(1)
        return torch.full((40, 48), 8)

    monkeypatch.setattr(hc, "inspect_rank", inspect)
    monkeypatch.setattr(hc, "replay", lambda d: dict(result=d["rank"] / 1000))
    monkeypatch.setattr(hc.golden, "case", load)
    monkeypatch.setattr(sys, "argv", ["replay", "private"])
    assert hc.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report == dict(
        status="HC_REPLAY_ONLY",
        ranks=8,
        layers=40,
        attention_input_checked=False,
        max_row_relative_l2=dict(result=0.007),
    )
    monkeypatch.setattr(
        hc.golden, "case", lambda p, r: dict(load(p, r), expected={"hc_attn_input": 1} if r else {})
    )
    assert hc.main() == 1
    assert json.loads(capsys.readouterr().out) == {"status": "HC_REPLAY_INPUT_OR_RUNTIME_ERROR"}
    monkeypatch.setattr(hc.golden, "case", lambda p, r: dict(load(p, r), case_id=str(r)))
    assert hc.main() == 1
    assert json.loads(capsys.readouterr().out) == {"status": "HC_REPLAY_INPUT_OR_RUNTIME_ERROR"}


def test_mixed_history_and_all_masked():
    src = dict(
        token=torch.arange(64, dtype=I32),
        history=torch.arange(64 * 3, dtype=I32).reshape(64, 3),
        mask=torch.arange(64, dtype=I32) % 2,
    )
    table = dict(
        factors=torch.tensor([1, 3, 5, 7]),
        origins=torch.arange(24, dtype=I32) * 31,
        moduli=torch.full((24,), 31, dtype=I32),
    )
    for masked in (False, True):
        if masked:
            src["mask"].fill_(1)
        _, _, ids = hc.admission(src["token"], src["history"], src["mask"], table)
        table.update(
            ids=ids,
            codes=(ids[:, None] % 113).to(torch.int8).repeat(1, 256),
            scales=torch.ones(len(ids), 8),
        )
        out = hc.embedding(src, table).view(64, 24, 256)
        assert not out[src["mask"].bool()].any()
        if not masked:
            for head in range(24):
                key = 2
                for j, scale in enumerate((3, 5, 7)[: head // 8 + 1]):
                    key ^= (6 + j) * scale
                assert out[2, head].eq((31 * head + key % 31) % 113).all()
            table["ids"] = ids.flip(0)
            with pytest.raises(ValueError):
                hc.embedding(src, table)
