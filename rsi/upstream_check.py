"""Explicit offline CPU differential checks against reviewed, hash-locked definitions."""

import ast
import enum
import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import torch

if __package__:
    from . import upstream
else:
    import upstream

sys.path.insert(0, str(upstream.HERE.parent))
from mega.pod import expert_inputs, native_weights
from mega.quant import quantize_rows  # noqa: E402
from mega.v41 import build_layer_plan, gate_top6, shifted_mhc
from tools.mega_route_replay import replay  # noqa: E402


def extract(files, path, names, namespace):
    # Only for the reviewed pins. Never import an upstream package or run collection,
    # fixtures with side effects, build hooks or a CLI in this process.
    text = files[path]
    if upstream.digest(text) != upstream.HASHES[path]:
        raise ValueError("unverified function source")
    nodes = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            node.decorator_list = []
            if node.name in ("make_topk", "make_physical_map", "make_inputs") and (
                path.endswith("/test_mega_moe.py") or path.endswith("/test_mega_gate.py")
            ):
                # The two upstream generators hardcode the NPU. Retarget only explicit device keywords.
                for part in ast.walk(node):
                    if (
                        isinstance(part, ast.keyword)
                        and part.arg == "device"
                        and isinstance(part.value, ast.Constant)
                        and part.value.value == "npu"
                    ):
                        part.value.value = "cpu"
            nodes.append(node)
    if [node.name for node in nodes] != names:
        raise ValueError("re-audit upstream definitions")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), namespace)


def pod_checks(files):
    env = dict(torch=torch, BLOCK_N=256)
    extract(files, "deepgemm/tests/generators.py", ["ceil_to_ue8m0"], env)
    extract(
        files,
        "pod/tests/test_mega_mhc.py",
        ["make_inputs", "quantize_fp8", "quantize_mxfp4", "_sinkhorn_reference", "mhc_reference"],
        env,
    )
    extract(
        files,
        "pod/deep_gemm/mega/inference.py",
        [
            "_transform_weight_nz",
            "_interleave_weights",
            "_reshape_weights",
            "_scale_fp4_weight_sf",
            "transform_weights_for_mega_moe",
        ],
        env,
    )
    inputs, _ = env["make_inputs"](64, 5120, 2026, device="cpu")
    ref = env["mhc_reference"](**inputs, sf_layout="row")
    y = shifted_mhc(**inputs, sf_layout="row")["y_bf16"]
    assert torch.equal(y, ref["y_bf16"])
    packed = expert_inputs(y)
    for name in packed:
        expected = ref[name.replace("_routed", "")]
        assert torch.equal(packed[name].view(torch.uint8), expected.view(torch.uint8)), name
    # Tie-to-even, saturation, zero groups, scale boundary and sign ordering.
    y[0] = 0
    y[1, :12] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5, -6, 7.25, -0.0, 0.5, -1])
    y[2, :32] = 7.28125
    out = expert_inputs(y)
    a4, sf = env["quantize_mxfp4"](y)
    assert torch.equal(out["y_fp4"], a4) and torch.equal(out["y_routed_sf"], sf)
    assert not torch.equal(sf, out["y_fp8_routed_sf"])
    assert not torch.equal(a4, env["quantize_mxfp4"](y, 6.0)[0])
    yield "pod_b64_mhc_bf16_fp8_fp4_edges"
    rng = torch.Generator().manual_seed(74)
    for shared in (False, True):

        def raw(n, k, shared=shared):
            dims = () if shared else (1,)
            data = torch.randint(
                0, 255, (*dims, n, k if shared else k // 2), dtype=torch.uint8, generator=rng
            )
            sf = torch.randint(100, 133, (*dims, n, k // 32), dtype=torch.uint8, generator=rng)
            return data.view(torch.float8_e4m3fn if shared else torch.int8), sf.view(torch.int16)

        inputs = raw(4608, 5120), raw(5120, 2304)
        actual = native_weights(*inputs, shared=shared)
        transform = env["transform_weights_for_mega_moe"]
        native, control = transform(*inputs, input_dtype=torch.int8), transform(*inputs)
        for (w, scale), (expected, sf), (old, biased) in zip(actual, native, control, strict=True):
            assert torch.equal(w.view(torch.uint8), expected.view(torch.uint8))
            assert torch.equal(scale, sf)
            if shared:
                assert torch.equal(old.view(torch.uint8), w.view(torch.uint8)) and torch.equal(
                    scale, biased
                )
            else:
                assert not torch.equal(old, w)
                assert torch.equal(scale.view(torch.uint8) + 6, biased.view(torch.uint8))
        yield "pod_shared_fp8_nz" if shared else "pod_routed_w4a4_nz_vs_a8"


def run(files):
    if not __debug__:
        raise RuntimeError("Python -O disables upstream assertions")
    upstream.verify(files)
    results = []
    v = dict(
        DeepseekV41Config=lambda text_config: SimpleNamespace(**text_config),
        build_layer_plan=build_layer_plan,
    )
    tests = [
        "test_builds_expected_source_groups",
        "test_layer_26_resolves_layer_20_kv_and_layer_24_index",
        "test_source_roles_and_engram_slots",
    ]
    extract(files, "vllm/tests/ut/models/test_deepseek_v41_layer_plan.py", ["text_config", *tests], v)
    for name in tests:
        v[name](v["text_config"]())
        results.append(name)
    dg = dict(torch=torch)
    extract(files, "deepgemm/tests/generators.py", ["ceil_to_ue8m0"], dg)
    extract(
        files,
        "deepgemm/tests/test_mega_mhc.py",
        ["make_inputs", "make_outputs", "quantize_fp8", "_sinkhorn_reference", "mhc_reference"],
        dg,
    )
    for rows in (1, 33, 64, 65):
        inputs, _ = dg["make_inputs"](rows, 5120, 2026, device="cpu")
        for layout in ("row", "col"):
            ref = dg["mhc_reference"](**inputs, sf_layout=layout)
            out = shifted_mhc(**inputs, sf_layout=layout)
            for key, expected in ref.items():
                actual = out[key]
                if key == "y_fp8":
                    actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=1e-5 if expected.dtype == torch.float else 0,
                    atol=1e-6 if expected.dtype == torch.float else 0,
                )
            spec = dg["make_outputs"](inputs, layout)["y_routed_sf" if layout == "row" else "y_gemm_sf"]
            assert out["y_sf"].stride() == spec.stride()
            results.append(f"mega_mhc_{layout}_{rows}")
    gate = dict(torch=torch, F=torch.nn.functional)
    extract(
        files,
        "deepgemm/tests/test_mega_gate.py",
        ["calc_diff", "make_physical_map", "make_inputs", "check_correctness"],
        gate,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(512)
        inp = gate["make_inputs"](64, 5120, 384)
    logits = inp["x"].float() @ inp["weight"].float().T
    for use_bias in (False, True):
        trial = inp if use_bias else dict(inp, bias=None)
        outputs, _ = gate_top6(logits, trial["bias"], trial["to_physical_map"], trial["logical_count"])
        gate["check_correctness"](outputs, logits, trial)
        results.append(f"mega_gate_bias_{use_bias}")
    extract(files, "deepgemm/tests/test_mega_moe.py", ["make_topk"], gate)
    for mode in ("uniform", "skew"):
        routes = [
            gate["make_topk"](64, 6, 384, 100 + rank, routing=mode, num_ranks=8)[0].tolist()
            for rank in range(8)
        ]
        full = replay(routes, 1)
        for waves in (2, 4, 8):
            split = replay(routes, waves)
            assert (
                full["visits"] <= split["visits"]
                and full["max_jobs_per_rank"] == split["max_jobs_per_rank"]
            )
            assert full["remote_assignments"] == split["remote_assignments"]
        results.append(f"mega_moe_route_{mode}")
    env = dict(
        torch=torch,
        enum=enum,
        Tuple=Tuple,
        kk=SimpleNamespace(is_on_ascend_platform=lambda: True),
        _E2M1_MAGNITUDES=torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]),
    )
    extract(
        files,
        "flashmla/tests/quant.py",
        ["KVCacheLayout", "_cast_scale_inv_to_ue8m0", "_quantize_to_e2m1", "quantize_k_cache"],
        env,
    )
    x = torch.randn(2, 128, 1, 512, generator=torch.Generator().manual_seed(7)).bfloat16()
    x[0, 0] = 0
    x[0, 1, 0, :10] = torch.tensor([-0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -6.0])
    for layout, width in zip(env["KVCacheLayout"], (528, 288), strict=True):
        expected = env["quantize_k_cache"](x, layout)
        actual = quantize_rows(x.reshape(-1, 512), width)
        torch.testing.assert_close(actual, expected.view(torch.uint8).reshape_as(actual), rtol=0, atol=0)
        results.append(f"flashmla_{width}")
    results.extend(pod_checks(files))
    return dict(scope="cpu-only", commits=upstream.PINS, passed=results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=upstream.DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(upstream.read_bundle(args.upstream)), indent=2))
