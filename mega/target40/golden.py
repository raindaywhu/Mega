"""One-rank trusted, prepacked replay bundle. See docs/V8.md for the schema."""

import hashlib
from pathlib import Path

import torch

from mega.check_chain import check_rows

from .backbone import BANKS, C2, ENGRAM, INDEXED, check


def move(x, device):
    if isinstance(x, dict):
        return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [move(v, device) for v in x]
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu":
        raise ValueError("expected prepacked CPU tensors")
    # Transfer raw bytes for dtypes not supported by older NPU copy kernels.
    if x.dtype == torch.float8_e4m3fn:
        return x.view(torch.uint8).to(device).view(x.dtype)
    return x.to(device)


def case(path, rank):
    # Load only local trusted data, never Python objects or saved device addresses.
    data = torch.load(Path(path) / f"rank{rank}.pt", map_location="cpu", weights_only=True, mmap=True)
    if (
        data["format"] != "mega-v8"
        or data["rank"] != rank
        or type(data["pages"]) is not int
        or not 1 <= data["pages"] <= 8192
    ):
        raise ValueError("wrong v8 bundle header")
    for k in ("checkpoint", "reference", "case_id"):
        if not isinstance(data[k], str) or not data[k].strip():
            raise ValueError(f"missing provenance {k}")
    return data


def prepare(model, data, roots):
    src = data["inputs"]
    dev = model.device
    args = {k: src[k] for k in ("position", "token", "history", "mask", "pages")}
    args.update({k: move(src[k], dev) for k in ("embedding", "rotation", "rope", "final_weight")})
    layers = []
    if len(src["layers"]) != 40:
        raise ValueError("missing layers")
    for index, layer in enumerate(src["layers"]):
        w = move({k: v for k, v in layer.items() if k != "engram"}, dev)
        if index in ENGRAM:
            table = dict(layer["engram"])
            payload = tuple(table.pop(k) for k in ("ids", "codes", "scales"))
            table["fetch"] = lambda ids, payload=payload: payload
            for k in ("projection", "qk", "projection_sf"):
                if k in table:
                    table[k] = move(table[k], dev)
            w["engram"] = table
        layers.append(w)

    def copy(dst, x, name):
        dst.copy_(check(x, (dst.dtype, *dst.shape), name))

    if len(data["swa"]) != 40:
        raise ValueError("missing SWA cache")
    for i, x in enumerate(data["swa"]):
        copy(model.swa[i], x, "swa")
    for layer in BANKS:
        for name in ("long", "index", "ring") if layer in C2 else ("long", "index"):
            copy(model.banks[layer][name], data["banks"][layer][name], name)
    model.prepare(**args, roots=roots, layers=layers)
    for k, x in {**model.taps, "stats": model.stats, "result": model.ext["result"]}.items():
        check(data["expected"][k], (x.dtype, *x.shape), k)


def compare(model, data):
    if not model.taps:
        raise ValueError("golden replay requires capture")
    expected = data["expected"]
    if model.ext["error"].cpu().any():
        raise AssertionError("Engram row miss")
    src = data["inputs"]
    if not torch.equal(
        model.ext["history"].cpu(), torch.cat([src["token"][:, None], src["history"][:, :2]], 1)
    ):
        raise AssertionError("Engram history mismatch")
    rows = []
    for layer in range(40):
        if layer in INDEXED:
            epoch = INDEXED.index(layer)
            for k in ("used", "topk2", "mapped"):
                if not torch.equal(model.taps[k][epoch].cpu(), expected[k][epoch]):
                    raise AssertionError(f"L{layer} {k} differs")
        errors = {}
        for k in ("wo", "residual", "moe"):
            errors[k] = check_rows(f"L{layer} {k}", model.taps[k][layer], expected[k][layer])
        if not torch.equal(model.stats[layer].cpu(), expected["stats"][layer]):
            raise AssertionError(f"L{layer} expert histogram differs")
        rows.append(errors)
    result = model.ext["result"].cpu()
    if not (result.float().norm(dim=1) > 0).all():
        raise AssertionError("empty output row")
    return dict(
        case="golden",
        layers=rows,
        final_relative_l2=check_rows("final", result, expected["result"]),
        routes=model.stats.cpu().sum(1).tolist(),
        output_sha256=hashlib.sha256(bytes(result.view(torch.uint8).flatten().tolist())).hexdigest(),
    )


def save_case(folder, *, rank, pages, checkpoint, reference, case_id, inputs, swa, banks, expected):
    """Export a native reference step, preserving checkpoint packing and raw rows.

    Call before advancing KV. CPU tensors must be detached, contiguous snapshots,
    with one layer's tensor per field. Never serialize live POD roots or pointers.
    """
    from .backbone import admission

    if not 0 <= rank < 8 or len(inputs["layers"]) != 40 or len(swa) != 40:
        raise ValueError("incomplete rank")

    def cpu(x):
        if isinstance(x, dict):
            return {k: cpu(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [cpu(v) for v in x]
        if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or not x.is_contiguous():
            raise ValueError("expected contiguous CPU snapshot")
        # A small slice must not leak the entire parent storage into the bundle.
        return x.detach().clone() if x.untyped_storage().nbytes() != x.nbytes else x.detach()

    fields = {
        k: inputs[k]
        for k in (
            "position",
            "token",
            "history",
            "mask",
            "pages",
            "embedding",
            "rotation",
            "rope",
            "final_weight",
        )
    }
    layers = []
    for index, layer in enumerate(inputs["layers"]):
        w = dict(layer)
        if index in ENGRAM:
            t = dict(layer["engram"])
            _, _, ids = admission(fields["token"], fields["history"], fields["mask"], t)
            got, codes, scales = t.pop("fetch")(ids.clone())
            if not torch.equal(got, ids):
                raise ValueError("incomplete Engram coverage")
            w["engram"] = dict(t, ids=got, codes=codes, scales=scales)
        layers.append(w)
    data = dict(
        format="mega-v8",
        rank=rank,
        pages=pages,
        checkpoint=checkpoint,
        reference=reference,
        case_id=case_id,
        inputs=cpu(dict(fields, layers=layers)),
        swa=cpu(swa),
        banks=cpu(banks),
        expected=cpu(expected),
    )
    dest = Path(folder) / f"rank{rank}.pt"
    with dest.open("xb") as f:
        torch.save(data, f)
    return dest
