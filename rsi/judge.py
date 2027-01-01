"""Fresh process for each candidate. Independent integer oracle, no agent imports."""

import ctypes as C
import json
import random
import sys
import traceback


def spec():
    # Selected model's logical source layers, independent of the candidate.
    table = []
    for layer in range(40):
        key = max((x for x in (2, 8, 14, 20) if layer >= x), default=-1)
        index = max((x for x in (2, 8, 14, 20, 24, 28, 32, 36) if layer >= x), default=-1)
        table.extend([key, index])
    return table


def reference(inputs, active, delta, table):
    y = [-777] * (40 * 3 * 64)
    for row, value in enumerate(inputs[:active]):
        keys, selections = {-1: 0}, {-1: 0}
        for layer in range(40):
            a, b = table[2 * layer : 2 * layer + 2]
            if layer == a:
                pulse = delta if layer == 20 else 0
                keys[layer] = (value * 3 + layer + pulse + 17) % 32749
            if layer == b:
                selections[layer] = (value * 5 + layer + keys[a] + 11) % 32749
            value = (value * 7 + keys[a] * 3 + selections[b] + layer + 1) % 32749
            for lane, item in enumerate((keys[a], selections[b], value)):
                y[(layer * 3 + lane) * 64 + row] = item
    return y


def compare(gold, got):
    if len(gold) != len(got):
        return {"error": "size mismatch"}
    for i, (a, b) in enumerate(zip(gold, got, strict=False)):
        if a != b:
            return dict(
                layer=i // 192, role=["KV", "Index", "State"][i // 64 % 3], row=i % 64, expected=a, actual=b
            )
    return None


def evaluate(mode, seed, device):
    is_npu = mode == "npu"
    lib = C.CDLL("./p0_" + mode + ".so")
    fn = lib.p0
    fn.argtypes = [C.c_void_p] * 3 + [C.c_uint, C.c_int32, C.c_uint, C.c_void_p]
    fn.restype = C.c_int
    if is_npu:
        import torch
        import torch_npu  # noqa

        torch.npu.set_device(device)
        dev = "npu:" + str(device)
        buffers = [torch.empty(n, dtype=torch.int32, device=dev) for n in (64, 80, 40 * 192)]
        ptrs = [x.data_ptr() for x in buffers]
        stream = torch.npu.current_stream().npu_stream
    else:
        buffers = [(C.c_int32 * n)() for n in (64, 80, 40 * 192)]
        ptrs = [C.addressof(x) for x in buffers]
        stream = None

    rng = random.Random(seed)
    original = [rng.randrange(1, 20000) for _ in range(64)]
    table = spec()
    shifted = table.copy()
    # Metamorphic input, not a second model configuration. L24..27 reuse L20 index.
    for layer in range(24, 28):
        shifted[layer * 2 + 1] = 20
    # In-place replay tests the same allocation. One target call for each row below.
    cases = [
        ("full", 64, 0, 4),
        ("pulse20", 64, 181, 4),
        ("restore", 64, 0, 4),
        ("new_input", 64, 0, 4),
        ("changed_table", 64, 0, 4),
        ("tail", 63, 3, 4),
        ("empty_blocks", 1, 5, 4),
        ("all_empty", 0, 8, 4),
        ("odd", 17, 12, 2),
        ("replay_full", 64, 0, 4),
    ]
    for case, active, delta, grid in cases:
        inp = [x + 9 for x in original] if case == "new_input" else original
        md = shifted if case == "changed_table" else table
        for dst, src in zip(buffers, (inp, md, [-777] * (40 * 192)), strict=False):
            if is_npu:
                dst.copy_(torch.tensor(src, dtype=torch.int32))
            else:
                dst[:] = src
        if is_npu:
            torch.npu.synchronize()
        rc = fn(*ptrs, active, delta, grid, stream)
        if is_npu:
            torch.npu.synchronize()
        if rc:
            return dict(ok=False, case=case, error="host protocol/launch rc=" + str(rc))
        actual = buffers[-1].cpu().tolist() if is_npu else list(buffers[-1])
        for dst, src in zip(buffers, (inp, md), strict=False):
            data = dst.cpu().tolist() if is_npu else list(dst)
            if data != src:
                return dict(ok=False, case=case, error="input modified")
        diff = compare(reference(inp, active, delta, md), actual)
        if diff:
            return dict(ok=False, case=case, first_error=diff)
    return dict(
        ok=True,
        cases=len(cases),
        layers=40,
        scope=mode + "_single_rank_proxy",
        trace_verified=False,
        real_model=False,
    )


if __name__ == "__main__":
    try:
        result = evaluate(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
        print("P0_RESULT=" + json.dumps(result))
    except Exception:
        traceback.print_exc()
        sys.exit(2)
