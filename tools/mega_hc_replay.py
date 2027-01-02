"""CPU replay of the five target-state edges using trusted Mega v8 snapshots.

Wo and expert outputs are supplied observations. No device library, model
launch, measurement, or attempt to infer EP8 delivery from these values.
"""

import argparse
import json
from pathlib import Path

import torch

from mega import check_chain
from mega.target40 import golden
from mega.target40.backbone import BF, ENGRAM, EXPERT, EXT, HC, _raw_rows, admission, check
from tools.mega_weight_step import identity, inspect_rank


class Drift(Exception):
    """Only fixed stage names and layer numbers reach the caller."""


def mx_rows(codes, pairs):
    exponents = pairs.contiguous().view(torch.uint8)
    if (exponents == 255).any():
        raise ValueError("invalid exponent")
    return codes.float() * torch.exp2(exponents.float() - 127).repeat_interleave(32, 1)


def embedding(src, table):
    token, history, mask = (src[k] for k in ("token", "history", "mask"))
    _, _, ids = admission(token, history, mask, table)
    payload = (table["ids"], table["codes"], table["scales"])
    codes, sf = _raw_rows(dict(table, fetch=lambda _: payload), ids)
    if "projection_sf" in table:
        rows = mx_rows(codes.view(torch.float8_e4m3fn), sf)
    else:
        rows = (codes.float() * sf.repeat_interleave(32, 1)).bfloat16().float()
    # Resolve each head independently using the original pre-step history.
    # Masked requests need no stored rows, including a fully masked batch.
    x = token.long() * table["factors"][0]
    keys = []
    for j in range(3):
        x = x ^ (history[:, j].long() * table["factors"][j + 1])
        keys.append(x)
    wanted = torch.stack(keys, 1).repeat_interleave(8, 1) % table["moduli"] + table["origins"]
    active = mask == 0
    result = torch.zeros(64, 6144, dtype=torch.float32)
    result[active] = rows[torch.searchsorted(ids, wanted[active])].flatten(1)
    return result


def project(x, weight, sf):
    # Limit FP32 expansion to one group of output channels. Scale pairs are
    # stored [K/64, N] in the packed projection, unlike the [M, K/64] input.
    chunks = []
    for i, w in enumerate(weight.split(512)):
        base = 512 * i
        decoded = w.float() if sf is None else mx_rows(w, sf[:, base : base + len(w)].T)
        chunks.append(x @ decoded.T)
    return torch.cat(chunks, 1).bfloat16().float()


def post(state, x):
    h = state["comb"].transpose(1, 2) @ state["residual"].float()
    return (h + state["post"] * x.float()[:, None]).bfloat16().float()


def norm(x):
    return torch.nn.functional.rms_norm(x, (5120,), eps=1e-6)


def inject(h, projected, qk, mask):
    keys, values = projected.split((20480, 5120), 1)
    score = (norm(keys.reshape_as(h)) * norm(h) * qk).sum(-1) / 5120**0.5
    gate = score.abs().clamp_min(1e-6).sqrt().copysign(score).sigmoid().masked_fill(mask[:, None] != 0, 0)
    return (h + gate[:, :, None] * values[:, None]).bfloat16()


def advance(x, state, weights, layout):
    for key, spec in HC.items():
        check(weights[key], spec, key)
    out = check_chain.hc_ref(x, state, weights, layout)
    return dict(
        residual=out["new_residual"],
        pre=out["new_prev_mix"],
        post=out["new_post_mix"],
        comb=out["new_comb_res_mix"],
    ), out["y_bf16"]


def error(layer, stage, got, ref):
    try:
        return check_chain.check_rows(stage, got, ref)
    except AssertionError:
        raise Drift(layer, stage) from None


@torch.no_grad()
def replay(data):
    src, ref = data["inputs"], data["expected"]
    if len(src["layers"]) != 40:
        raise ValueError("expected 40 layers")
    for name in ("wo", "moe"):
        check(ref[name], (BF, 40, 64, 5120), name)
    check(ref["residual"], (BF, 40, 64, 4, 5120), "residual")
    check(ref["result"], EXT["result"], "result")
    check(src["final_weight"], EXT["final_weight"], "gamma")
    h = check(src["embedding"], (BF, 64, 5120), "embedding")
    zero = torch.zeros_like(h)
    initial = dict(
        post=torch.zeros(64, 4, 1, dtype=torch.float32),
        comb=torch.eye(4, dtype=torch.float32).repeat(64, 1, 1),
    )
    pre = torch.zeros_like(initial["post"])
    pre[:, 0] = 1
    state = dict(initial, residual=h[:, None].expand(-1, 4, -1), pre=pre)
    x = zero
    worst = dict(residual=0.0, route_weights=0.0)
    if "hc_attn_input" in ref:
        check(ref["hc_attn_input"], (BF, 40, 64, 5120), "hc_attn_input")
        worst["hc_attn_input"] = 0.0
    for layer, w in enumerate(src["layers"]):
        if layer in ENGRAM:
            table = w["engram"]
            qk = check(table["qk"], EXT["qk"], "qk")
            sf = table.get("projection_sf")
            if "projection_sf" in table:
                check(sf, (torch.int16, 96, 25600), "projection_sf")
            dtype = BF if sf is None else torch.float8_e4m3fn
            weight = check(table["projection"], (dtype, 25600, 6144), "projection")
            projected = project(embedding(src, table), weight, sf)
            injected = inject(post(state, x), projected, qk, src["mask"])
            # The prior FFN post has been applied exactly once. Preserve pre.
            state = dict(initial, residual=injected, pre=state["pre"])
            x = zero
        att, y_att = advance(x, state, w["attention"], "col")
        # Injected Wo bypasses QKV, so an incorrect previous pre-mix may
        # otherwise be invisible even when all downstream residuals agree.
        if not torch.isfinite(y_att).all():
            raise Drift(layer, "hc_attn_input")
        if "hc_attn_input" in ref:
            drift = error(layer, "hc_attn_input", y_att, ref["hc_attn_input"][layer])
            worst["hc_attn_input"] = max(worst["hc_attn_input"], drift)
        state, y = advance(ref["wo"][layer], att, w["ffn"], "row")
        drift = error(layer, "residual", state["residual"], ref["residual"][layer])
        worst["residual"] = max(worst["residual"], drift)
        for key, spec in EXPERT.items():
            check(w[key], spec, key)
        gate = check_chain.routes(y, w)
        if not torch.equal(gate["topk_idx"], ref["route_ids"][layer]):
            raise Drift(layer, "route_ids")
        drift = error(layer, "route_weights", gate["topk_weights"], ref["route_weights"][layer])
        worst["route_weights"] = max(worst["route_weights"], drift)
        x = ref["moe"][layer]
    raw = (state["pre"] * post(state, x)).sum(1).bfloat16().float()
    result = (norm(raw) * src["final_weight"].float()).bfloat16()
    if not (result.float().norm(dim=1) > 0).all():
        raise Drift(39, "empty_output")
    worst["result"] = error(39, "result", result, ref["result"])
    return worst


def group(path):
    counts = torch.zeros(40, 384, dtype=torch.int64)
    stats, worst = [], {}
    for rank in range(8):
        data = golden.case(path, rank)
        tap = "hc_attn_input" in data["expected"]
        if rank == 0:
            key, pages = identity(data), data["pages"]
            checked = tap
        if identity(data) != key or data["pages"] != pages or checked != tap:
            raise ValueError("mixed EP8 snapshots")
        stats.append(inspect_rank(data, counts))
        for field, value in replay(data).items():
            worst[field] = max(worst.get(field, 0.0), value)
        del data
    if not torch.equal(counts, torch.cat(stats, dim=1).long()):
        raise ValueError("inconsistent ordered routes and expert histograms")
    return dict(
        status="HC_REPLAY_ONLY",
        ranks=8,
        layers=40,
        attention_input_checked=checked,
        max_row_relative_l2=worst,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="trusted local EP8 snapshot directory")
    args = parser.parse_args()
    try:
        report = group(args.case)
    except Drift as exc:
        report = dict(status="HC_REPLAY_DRIFT", layer=exc.args[0], stage=exc.args[1])
    except Exception:
        report = dict(status="HC_REPLAY_INPUT_OR_RUNTIME_ERROR")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "HC_REPLAY_ONLY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
