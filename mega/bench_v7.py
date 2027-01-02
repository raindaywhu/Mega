"""B64 synthetic device comparison. Timing excludes setup, references and CPU transfers."""

# upstream-test: deepselect/tests/test.py::run_testcase
import argparse
import ctypes as ct
import hashlib
import json
import runpy
import statistics
from pathlib import Path

import torch

from mega.target40.attention import AttentionPair, AttentionV7


def validate_select(scores, ids):
    # Unordered ties are legal for the standalone DeepSelect score benchmark.
    # This never relaxes the exact logical-ID contract of the online candidate.
    index = ids.long()
    if (
        (index < 0).any()
        or (index >= scores.shape[1]).any()
        or (index.sort(1).values.diff(dim=1) == 0).any()
    ):
        raise ValueError("DeepSelect invalid IDs")
    if not torch.equal(scores.gather(1, index).sort(1, descending=True).values, scores.topk(512, 1).values):
        raise ValueError("DeepSelect dropped a larger score")
    stable = scores.argsort(dim=1, descending=True, stable=True)[:, :512]
    return int((index.sort(1).values != stable.sort(1).values).any(1).sum())


def prepare(pair, seed):
    drv = runpy.run_path("tests/target40/l2_l3_attn.py")
    drv["init"](pair, seed)
    gen = torch.Generator().manual_seed(seed)
    d = pair.data
    rows = pair.pages * 64
    n = torch.full((64,), rows, dtype=torch.int32)
    table = torch.randperm(64 * pair.pages, dtype=torch.int32, generator=gen).view(64, -1)
    sw = torch.arange(128, dtype=torch.int32).reshape(2, 64) * 128
    pair.configure(n, torch.zeros_like(n), table, sw)
    pair.z["sw_ids"].copy_(sw[:, :, None] + torch.arange(128, dtype=torch.int32))
    d["swa"].fill_(56)
    d["swa"][:, : 128 * 528].view(128, 128, 528)[:, :, 512:].fill_(127)
    d["rope"].zero_()
    d["rope"][:, :32].fill_(1)
    d["ring"].zero_()
    d["wk"].zero_()
    d["norm"].fill_(1)
    d["knorm"].fill_(1)
    # Stream page batches; avoid a second copy of the large device caches.
    # The index has BF16 ties. Unused pitch bytes remain untouched.
    for off in range(0, len(table.flatten()), 512):
        end = min(len(table.flatten()), off + 512)
        size = end - off
        page = torch.randint(0, 256, (size, 64, 64), generator=gen, dtype=torch.uint8)
        d["index"][off:end, :4096].copy_(page.flatten(1))
        d["index"][off:end, 4096:4352].fill_(127)
        long = torch.empty(size, 64, 288, dtype=torch.uint8)
        long[:, :, :256] = torch.randint(1, 127, (size, 64, 1), generator=gen, dtype=torch.uint8)
        long[:, :, 256:] = 56
        d["long"][off:end, : 64 * 288].copy_(long.flatten(1))


def timed(f, burst):
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(burst):
        f()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000.0 / burst


def measure(pair, rounds, burst, select):
    def lean():
        pair.online = False
        pair.launch()

    def online():
        pair.online = True
        pair.launch()

    runs = dict(v6=lambda: AttentionPair.launch(pair), lean=lean, online=online)
    report = dict(rows=pair.pages * 64, partial_bytes=pair.partial.nbytes)
    base = None
    for name, f in runs.items():
        pair.data["logits"].fill_(float("nan"))
        pair.data["topk2"].fill_(-1)
        pair.z["out"].fill_(float("nan"))
        f()
        torch.npu.synchronize()
        got = [pair.data["topk2"].cpu(), pair.data["mapped"].cpu(), pair.z["out"].cpu()]
        scores = pair.data["logits"][:, : pair.pages * 64].cpu()
        if base is None:
            base = got
            if (
                not torch.isfinite(scores).all()
                or not torch.isfinite(got[-1]).all()
                or not torch.equal(got[0], scores.argsort(dim=1, descending=True, stable=True)[:, :512])
            ):
                raise ValueError("bad full-score control")
        elif not all(torch.equal(x, y) for x, y in zip(base, got, strict=True)):
            raise ValueError(f"{name} differs from control")
        if name == "online" and not scores.isnan().all():
            raise ValueError("materialized scores")
    if select:
        lean()
        raw = torch.empty_like(pair.data["topk2"])
        lib = ct.CDLL(str(Path("build/select_probe.so").resolve()))
        lib.mega_select_b64.argtypes = [ct.c_void_p] * 3 + [ct.c_uint, ct.c_void_p]

        def invoke():
            rc = lib.mega_select_b64(
                pair.data["logits"].data_ptr(),
                pair.data["length"].data_ptr(),
                raw.data_ptr(),
                pair.stride,
                torch.npu.current_stream().npu_stream,
            )
            if rc:
                raise RuntimeError(f"DeepSelect launch {rc}")

        invoke()
        torch.npu.synchronize()
        report["different_tie_rows"] = validate_select(
            pair.data["logits"][:, : pair.pages * 64].cpu(), raw.cpu()
        )
        runs["selector_only"] = invoke
    samples = {name: [] for name in runs}
    for f in runs.values():
        for _ in range(3):
            f()
    torch.npu.synchronize()
    for _ in range(rounds):
        for name in [*runs, *reversed(runs)]:
            samples[name].append(timed(runs[name], burst))
    return dict(
        **report, burst=burst, us=samples, median_us={k: statistics.median(v) for k, v in samples.items()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--rows", nargs="+", type=int, default=[512, 4096, 65536])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--burst", type=int, default=10)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.burst) < 1 or any(n < 512 or n > 524288 or n % 64 for n in args.rows):
        parser.error("positive sample sizes and 512..524288 compressed rows, multiple of 64 required")
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    binaries = ["target40"] + (["select_probe"] if args.select else [])
    hashes = {k: hashlib.sha256(Path(f"build/{k}.so").read_bytes()).hexdigest() for k in binaries}
    for n in args.rows:
        pair = AttentionV7(reserve_scores=True, pages=n // 64, device=f"npu:{args.device}")
        prepare(pair, 804)
        print(
            json.dumps(
                dict(
                    device=args.device,
                    sha=hashes,
                    synthetic=True,
                    **measure(pair, args.rounds, args.burst, args.select),
                )
            ),
            flush=True,
        )
        del pair


if __name__ == "__main__":
    main()
