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
    cache_evidence(data["expected"])
    routes = route_evidence(data["expected"])
    for k, x in {**model.taps, "stats": model.stats, "result": model.ext["result"]}.items():
        if not routes and k in ("route_ids", "route_weights"):
            continue
        check(data["expected"][k], (x.dtype, *x.shape), k)


CACHE_SPEC = {
    "swa_step": (torch.uint8, 40, 64, 528),
    "long_step": (torch.uint8, 4, 64, 288),
    "index_step": (torch.uint8, 4, 64, 68),
    "ring_step": (torch.float32, 3, 64, 2, 512),
}


def cache_evidence(expected):
    keys = set(CACHE_SPEC).intersection(expected)
    if keys:
        if len(keys) != len(CACHE_SPEC):
            raise ValueError("supply all four cache snapshots")
        for key, spec in CACHE_SPEC.items():
            check(expected[key], spec, key)
    return bool(keys)


def cache_rows(swa, banks, position, pages):
    """Snapshot written rows after a step. Call separately on native reference state.

    Fetch only touched pages/rows. For C2 with no append, zero out the
    corresponding reference row instead of dereferencing an invalid KV index.
    """
    pos = check(position, (torch.int32, 64), "position").long()
    b = torch.arange(64)

    def take(x, rows):
        return x.index_select(0, rows.to(x.device)).cpu()

    out = {k: [] for k in CACHE_SPEC}
    for x in swa:
        out["swa_step"].append(take(x.view(-1, 528), 128 * b + pos % 128))
    for src in BANKS:
        t = banks[src]
        if src in C2:
            out["ring_step"].append(take(t["ring"].view(-1, 2, 512), 32 * b + pos % 32))
        logical = pos if src == 20 else pos // 2
        page = pages[src][b, logical // 64].long()
        slot = logical % 64
        latent = take(t["long"].view(-1, 288), page * 64 + slot)
        raw = take(t["index"], page)
        key = raw[:, :4096].view(64, 64, 64)[b, slot]
        scale = raw[:, 4096:].view(64, 64, 4)[b, slot]
        index = torch.cat([key, scale], 1)
        if src in C2:
            latent[pos % 2 == 0] = 0
            index[pos % 2 == 0] = 0
        out["long_step"].append(latent)
        out["index_step"].append(index)
    return {k: torch.stack(v) for k, v in out.items()}


def check_cache_layer(layer, cache, expected):
    for k in CACHE_SPEC:
        layers = range(40) if k == "swa_step" else C2 if k == "ring_step" else BANKS
        if layer in layers:
            idx = layers.index(layer)
            # Strict even for FP32 ring state. Catch stale bytes and signed zero.
            a = cache[k][idx].view(torch.uint8)
            b = expected[k][idx].view(torch.uint8)
            if not torch.equal(a, b):
                request = int((a != b).view(64, -1).any(1).nonzero()[0, 0])
                raise AssertionError(f"L{layer} {k} differs at request {request}")


def route_evidence(expected):
    if ("route_ids" in expected) != ("route_weights" in expected):
        raise ValueError("supply both ordered expert IDs and weights")
    return "route_ids" in expected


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
    caches = cache_evidence(expected)
    if caches:
        cache = cache_rows(model.swa, model.banks, src["position"], src["pages"])
    routes = route_evidence(expected)
    if routes:
        ids = model.taps["route_ids"].cpu()
        weights = model.taps["route_weights"].cpu()
    rows = []
    for layer in range(40):
        if caches:
            check_cache_layer(layer, cache, expected)
        if layer in INDEXED:
            epoch = INDEXED.index(layer)
            for k in ("used", "topk2", "mapped"):
                if not torch.equal(model.taps[k][epoch].cpu(), expected[k][epoch]):
                    raise AssertionError(f"L{layer} {k} differs")
        errors = {}
        for k in ("wo", "residual"):
            errors[k] = check_rows(f"L{layer} {k}", model.taps[k][layer], expected[k][layer])
        if routes:
            ix = ids[layer]
            if ((ix < 0) | (ix >= 384)).any() or (ix.sort().values.diff() == 0).any():
                raise AssertionError(f"L{layer} invalid route_ids")
            if not torch.equal(ix, expected["route_ids"][layer]):
                raise AssertionError(f"L{layer} route_ids differ")
            errors["route_weights"] = check_rows(
                f"L{layer} route_weights", weights[layer], expected["route_weights"][layer]
            )
        errors["moe"] = check_rows(f"L{layer} moe", model.taps["moe"][layer], expected["moe"][layer])
        if not torch.equal(model.stats[layer].cpu(), expected["stats"][layer]):
            raise AssertionError(f"L{layer} expert histogram differs")
        rows.append(errors)
    result = model.ext["result"].cpu()
    if not (result.float().norm(dim=1) > 0).all():
        raise AssertionError("empty output row")
    return dict(
        case="golden",
        routes_checked=routes,
        cache_rows_checked=caches,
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
