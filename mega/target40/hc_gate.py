"""Native shifted-mHC -> BF16 Gate cross-layer differential (one launch)."""

import ctypes as ct
from pathlib import Path

import torch

PTR = ct.POINTER(ct.c_uint64)
B = 64
H = 5120
E = 384
HC = 4
NAME = [
    "x", "residual", "shifted_prev_mix", "post_mix", "comb_res_mix",
    "fn", "mix_scales", "mix_bases", "rmsnorm_weight", "gate_weight",
    "gate_bias", "workspace", "gate_scratch", "new_residual",
    "new_prev_mix", "new_post_mix", "new_comb_res_mix", "y_bf16", "y_fp8",
    "y_sf", "topk_idx", "topk_weights",
]


def ceil_to_ue8m0(x):
    bits = x.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xff
    mantissa = bits & ((1 << 23) - 1)
    exponent = exponent + (mantissa != 0).int()
    exponent = torch.where((bits >> 23) & 0xff == 0, torch.zeros_like(exponent), exponent)
    return (exponent.clamp(1, 255) << 23).view(torch.float32)


def quantize_fp8(y):
    tokens, hidden = y.shape
    groups = y.float().reshape(tokens, hidden // 32, 32)
    sf = ceil_to_ue8m0(groups.abs().amax(-1).clamp_min(1e-4) / 448.0)
    y_fp8 = (groups * sf.reciprocal().unsqueeze(-1)).to(torch.float8_e4m3fn).reshape_as(y)
    packed_sf = (sf.contiguous().view(torch.int32) // 2**23).to(torch.uint8).view(torch.int16)
    return y_fp8, packed_sf


def sinkhorn(value, repeat, eps):
    value = value.softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def calc_diff(x, y):
    x, y = x.cpu().double(), y.cpu().double()
    denominator = (x * x + y * y).sum()
    return 0.0 if denominator == 0 else float(1 - 2 * (x * y).sum() / denominator)


@torch.no_grad()
def reference(hc, gate_weight, gate_bias):
    x = hc["x"].float()
    residual = hc["residual"].float()
    post_mix = hc["post_mix"].float()
    comb = hc["comb_res_mix"].float()
    shifted = hc["shifted_prev_mix"].float()
    new_residual = x.unsqueeze(1) * post_mix
    new_residual = new_residual + torch.einsum("tij,tih->tjh", comb, residual)
    new_residual = new_residual.bfloat16()
    norm_input = (new_residual.float() * shifted).sum(dim=1).bfloat16()
    mixes = new_residual.flatten(1).float() @ hc["fn"].float().mT
    sqr = new_residual.float().square().sum((1, 2))
    mixes *= torch.rsqrt(sqr / (HC * H) + 2e-5).unsqueeze(1)
    scales = torch.cat((
        hc["mix_scales"][0].expand(HC),
        hc["mix_scales"][1].expand(HC),
        hc["mix_scales"][2].expand(HC * HC),
    ))
    mixes = mixes * scales + hc["mix_bases"].float()
    new_prev = (mixes[:, :HC].sigmoid().unsqueeze(2) + 3e-4).float()
    new_post = (mixes[:, HC:2 * HC].sigmoid() * 1.25).unsqueeze(2).float()
    new_comb = sinkhorn(mixes[:, 2 * HC:].view(-1, HC, HC), 20, 2e-6)
    nf = norm_input.float()
    y_fp32 = nf * torch.rsqrt(nf.square().mean(1) + 7e-6).unsqueeze(1) * (
        hc["rmsnorm_weight"].float() * 1.25)
    y_bf16 = y_fp32.bfloat16()
    y_fp8, y_sf = quantize_fp8(y_bf16)
    logits = y_bf16.float() @ gate_weight.float().mT
    scores = torch.nn.functional.softplus(logits).sqrt()
    ranking = scores + gate_bias.float()
    selected = ranking.topk(6, dim=1).indices
    s = scores.gather(1, selected)
    weights = s / (s.sum(dim=1, keepdim=True) + 1e-20) * 1.5
    return {
        "new_residual": new_residual, "new_prev_mix": new_prev,
        "new_post_mix": new_post, "new_comb_res_mix": new_comb,
        "y_bf16": y_bf16, "y_fp8": y_fp8, "y_sf": y_sf,
        "topk_idx": selected, "topk_weights": weights,
        "ranking": ranking, "scores": scores,
    }


class HCGate:
    def __init__(self, *, device="npu", library=None, seed=2027):
        self.device = torch.device(device)
        self.lib = ct.CDLL(str(Path(library or "build/target40.so").resolve()))
        self.lib.mega_hc_gate_b64.argtypes = [PTR, ct.c_uint, ct.c_void_p]
        self.lib.mega_hc_gate_b64.restype = ct.c_int
        self.lib.mega_gate_b64.argtypes = [PTR, ct.c_uint, ct.c_void_p]
        self.lib.mega_gate_b64.restype = ct.c_int
        g = torch.Generator().manual_seed(seed)

        def randn(shape, dtype=torch.bfloat16):
            return torch.randn(shape, dtype=dtype, generator=g)

        self.cpu = {
            "x": randn((B, H)),
            "residual": randn((B, HC, H)),
            "post_mix": randn((B, HC, 1), torch.float32).sigmoid(),
            "comb_res_mix": torch.rand((B, HC, HC), generator=g),
            "shifted_prev_mix": randn((B, HC, 1), torch.float32).sigmoid(),
            "fn": randn((HC * (HC + 2), HC * H), torch.float32).mul_(1e-2),
            "mix_scales": randn((3,), torch.float32).mul_(0.1),
            "mix_bases": randn((HC * (HC + 2),), torch.float32).mul_(0.1),
            "rmsnorm_weight": randn((H,), torch.float32).mul_(0.1).add_(1).bfloat16(),
            "gate_weight": randn((E, H)).mul_(H ** -0.5),
            "gate_bias": randn((E,), torch.float32),
        }
        for _ in range(3):
            self.cpu["comb_res_mix"] /= self.cpu["comb_res_mix"].sum(-1, keepdim=True)
            self.cpu["comb_res_mix"] /= self.cpu["comb_res_mix"].sum(-2, keepdim=True)
        specs = {
            "x": (torch.bfloat16, B, H),
            "residual": (torch.bfloat16, B, HC, H),
            "shifted_prev_mix": (torch.float32, B, HC, 1),
            "post_mix": (torch.float32, B, HC, 1),
            "comb_res_mix": (torch.float32, B, HC, HC),
            "fn": (torch.float32, 24, HC * H),
            "mix_scales": (torch.float32, 3),
            "mix_bases": (torch.float32, 24),
            "rmsnorm_weight": (torch.bfloat16, H),
            "gate_weight": (torch.bfloat16, E, H),
            "gate_bias": (torch.float32, E),
            "workspace": (torch.float32, 13312),
            "gate_scratch": (torch.float32, B, E),
            "new_residual": (torch.bfloat16, B, HC, H),
            "new_prev_mix": (torch.float32, B, HC, 1),
            "new_post_mix": (torch.float32, B, HC, 1),
            "new_comb_res_mix": (torch.float32, B, HC, HC),
            "y_bf16": (torch.bfloat16, B, H),
            "y_fp8": (torch.float8_e4m3fn, B, H),
            "topk_idx": (torch.int64, B, 6),
            "topk_weights": (torch.float32, B, 6),
        }
        self.tensors = {
            k: torch.empty(shape, dtype=dtype, device=self.device) for k, (dtype, *shape) in specs.items()
        }
        sf = torch.empty_strided((B, 80), (1, B), dtype=torch.int16, device=self.device)
        self.tensors["y_sf"] = sf
        for k, v in self.cpu.items():
            self.tensors[k].copy_(v.to(self.device))
        self.tensors["workspace"].zero_()
        self.tensors["gate_scratch"].zero_()
        order = [self.tensors[k] for k in NAME]
        addresses = tuple(t.data_ptr() for t in order)
        if any(a % 32 for a in addresses):
            raise ValueError("unaligned tensor")
        self.addresses = addresses
        self.host = (ct.c_uint64 * len(NAME))(*addresses)
        self.outputs = {k: self.tensors[k] for k in (
            "new_residual", "new_prev_mix", "new_post_mix", "new_comb_res_mix",
            "y_bf16", "y_fp8", "y_sf", "topk_idx", "topk_weights")}

    def launch(self):
        stream = torch.npu.current_stream(self.device).npu_stream
        rc = self.lib.mega_hc_gate_b64(self.host, len(self.host), stream)
        if rc:
            raise RuntimeError(f"mega_hc_gate_b64 failed {rc}")
        torch.npu.synchronize()
        return self.outputs

    def launch_gate(self):
        stream = torch.npu.current_stream(self.device).npu_stream
        rc = self.lib.mega_gate_b64(self.host, len(self.host), stream)
        if rc:
            raise RuntimeError(f"mega_gate_b64 failed {rc}")
        torch.npu.synchronize()
        return self.outputs


def check(device="npu"):
    case = HCGate(device=device)
    ref = reference(case.cpu, case.cpu["gate_weight"], case.cpu["gate_bias"])
    case.tensors["y_bf16"].copy_(ref["y_bf16"].to(case.device))
    case.tensors["gate_scratch"].zero_()
    gate_out = case.launch_gate()
    print("gate-only topk[0]", gate_out["topk_idx"].cpu()[0].tolist(),
          "ref", ref["topk_idx"][0].tolist(),
          "unique", gate_out["topk_idx"].cpu().unique(dim=0).shape[0], flush=True)
    case.tensors["gate_scratch"].zero_()
    out = case.launch()
    report = {}
    for name in ("new_residual", "new_prev_mix", "new_post_mix", "new_comb_res_mix"):
        report[name] = calc_diff(out[name].cpu(), ref[name])
    report["y_bf16"] = calc_diff(out["y_bf16"].cpu(), ref["y_bf16"])
    report["y_fp8"] = calc_diff(out["y_fp8"].cpu().float(), ref["y_fp8"].float())
    actual_sf = out["y_sf"].cpu()
    report["y_sf"] = calc_diff(actual_sf, ref["y_sf"])
    # Gate ranking uses the actual HC BF16 activation and float32 CPU GEMM.
    logits = out["y_bf16"].cpu().float() @ case.cpu["gate_weight"].float().mT
    scores = torch.nn.functional.softplus(logits).sqrt()
    ranking = scores + case.cpu["gate_bias"]
    topk = out["topk_idx"].cpu()
    assert topk.shape == (B, 6) and topk.dtype == torch.int64
    selected_ranking = ranking.gather(1, topk).sort(dim=1, descending=True).values
    reference_ranking = ranking.topk(6, dim=1).values
    tol = 1e-5 + 1e-5 * ranking.abs().amax(dim=1, keepdim=True)
    report["gate_ranking_max_error"] = float((selected_ranking - reference_ranking).abs().max())
    report["gate_ranking_tol"] = float(tol.max())
    report["scratch_logits_diff"] = calc_diff(case.tensors["gate_scratch"].cpu(), logits)
    nr = out["new_residual"].cpu().float()
    rr = ref["new_residual"].float()
    row_err = (nr - rr).abs().amax(dim=(1, 2))
    print("new_residual per-row maxerr", row_err[:16].tolist())
    print("new_residual sample", nr[0, 0, :4].tolist(), "ref", rr[0, 0, :4].tolist())
    print("comb", out["new_comb_res_mix"].cpu()[0].tolist(), "ref", ref["new_comb_res_mix"][0].tolist())
    print("prev", out["new_prev_mix"].cpu()[0, :, 0].tolist(), "ref", ref["new_prev_mix"][0, :, 0].tolist())
    print("topk actual[0]", topk[0].tolist(), "ref", ref["topk_idx"][0].tolist())
    print("topk actual[1]", topk[1].tolist(), "ref", ref["topk_idx"][1].tolist())
    print("topk unique rows", topk.unique(dim=0).shape[0])
    print("nobias topk[0]", scores[0].topk(6).indices.tolist(),
          "rank", scores[0].topk(6).values.tolist(),
          "bias", case.cpu["gate_bias"].topk(6).indices.tolist())
    print("actual rank row0", ranking[0].gather(0, topk[0]).tolist())
    print("ref rank row0", reference_ranking[0].tolist())
    print("ranking error rows", (selected_ranking - reference_ranking).abs().amax(1)[:8].tolist())
    print("scratch sample", case.tensors["gate_scratch"].cpu()[0, :4].tolist(),
          "logits", logits[0, :4].tolist())
    for name, value in report.items():
        print(f" ? {name:26s} {value:.6g}", flush=True)
    assert torch.all((selected_ranking - reference_ranking).abs() <= tol)
    selected_scores = scores.gather(1, topk)
    ref_weights = selected_scores / (selected_scores.sum(dim=1, keepdim=True) + 1e-20) * 1.5
    report["gate_weights_diff"] = calc_diff(out["topk_weights"].cpu(), ref_weights)
    assert report["gate_weights_diff"] < 1e-8
    for name, value in report.items():
        if name.startswith("gate_"):
            continue
        limit = 2e-4 if name == "y_fp8" else 5e-5
        assert value < limit, (name, value)
    # Same inputs, repeated launch must be bitwise identical.
    first = {k: v.clone() for k, v in out.items()}
    again = case.launch()
    for k, v in again.items():
        assert torch.equal(v.contiguous().view(torch.uint8), first[k].contiguous().view(torch.uint8)), k
    for name, value in report.items():
        print(f" > {name:26s} {value:.6g}", flush=True)
    print("PASS hc_gate_b64", flush=True)


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    check()
