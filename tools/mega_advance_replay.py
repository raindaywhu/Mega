"""Opt-in, captured EP8 correctness replay. No timing, restore or second pack."""

import argparse
import contextlib
import json
import os
import re
from pathlib import Path

import torch

from mega.target40 import golden
from mega.target40.backbone import ENGRAM, Backbone40, check

# Use the selected tool checkout even when the candidate also contains older tools.
# The model and receipt checker still come from the candidate's PYTHONPATH.
if __package__:
    from . import mega_advance_check as audit
    from . import mega_weight_step as bench
else:
    import mega_advance_check as audit
    import mega_weight_step as bench


class CapturedPair(Backbone40):
    """Keep the original Engram bindings and change only their CPU row source."""

    def select_rows(self, data):
        if not hasattr(self, "sources"):
            self.sources = {layer: audit.StepRows() for layer in ENGRAM}
        for layer, source in self.sources.items():
            table = data["inputs"]["layers"][layer]["engram"]
            source.payload = tuple(table[k] for k in ("ids", "codes", "scales"))

    def prepare(self, **kwargs):
        # golden.prepare builds fresh layer dictionaries with single-step callbacks.
        for layer, source in self.sources.items():
            kwargs["layers"][layer]["engram"]["fetch"] = source
        super().prepare(**kwargs)


@contextlib.contextmanager
def consensus(agree, stage):
    # Numerical and input mismatches are group decisions. Let device runtime
    # faults propagate without a recovery collective on a faulty device.
    try:
        yield
    except (AssertionError, ValueError, KeyError):
        agree(False)
        raise
    if not agree(True):
        raise RuntimeError(f"peer rejected {stage}")


def verify_inputs(model, first, second):
    audit.transition(first, second)
    if not model.taps:
        raise ValueError("two-step correctness requires capture")
    for data in (first, second):
        expected = data["expected"]
        if not golden.cache_evidence(expected) or not golden.route_evidence(expected):
            raise ValueError("need cache and ordered route evidence for both steps")
        for name, dst in {**model.taps, "stats": model.stats, "result": model.ext["result"]}.items():
            check(expected[name], (dst.dtype, *dst.shape), name)


def replay(model, roots, first, second, digest, sync, agree):
    """Run one rank. All ranks must finish and accept T before any can issue T+1."""
    reports = []
    for step, data in enumerate((first, second)):
        with consensus(agree, f"admission {step}"):
            if step == 0:
                verify_inputs(model, first, second)
            model.select_rows(data)
            if step == 0:
                golden.prepare(model, data, roots)
            else:
                src = data["inputs"]
                model.advance(
                    token=src["token"],
                    mask=src["mask"],
                    **{k: golden.move(src[k], model.device) for k in ("embedding", "rope", "rotation")},
                )
            sync()
        model.launch()
        sync()
        model.finish()
        with consensus(agree, f"step {step}"):
            report = golden.compare(model, data)
            if step == 0 and report["output_sha256"] != digest:
                raise AssertionError("T differs from the accepted captured replay")
        reports.append(report)
    return reports


def worker(first, second, ref, outputs, folder):
    with bench.ep8_group(first, ref, CapturedPair, capture=True) as (model, data, roots, dist):
        rank = model.rank
        following = golden.case(second, rank)

        def agree(ok):
            vote = torch.tensor([int(ok)], dtype=torch.int32, device=model.device)
            dist.all_reduce(vote, op=dist.ReduceOp.SUM)
            return vote.item() == 8

        reports = replay(model, roots, data, following, outputs[rank], torch.npu.synchronize, agree)
    row = dict(
        rank=rank,
        run=folder.name,
        evidence=ref["evidence"],
        binary=ref["binary"],
        pod=bench.digest(bench.POD_LIB),
        capture=True,
        following=bench.identity(following),
        cases=reports,
    )
    with (folder / f"rank{rank}.json").open("x") as stream:
        json.dump(row, stream)


def summarize(ref, outputs, following, folder):
    source = ref["provenance"]
    if following["case_id"] == source["case_id"] or any(
        following[k] != source[k] for k in ("checkpoint", "reference")
    ):
        raise ValueError("invalid successor identity")
    rows = []
    pod = bench.digest(bench.POD_LIB)
    for rank in range(8):
        row = json.loads((folder / f"rank{rank}.json").read_text())
        if (
            type(row["rank"]) is not int
            or row["rank"] != rank
            or row["run"] != folder.name
            or row["evidence"] != ref["evidence"]
            or row["binary"] != ref["binary"]
            or row["pod"] != pod
            or row["capture"] is not True
            or row["following"] != following
            or len(row["cases"]) != 2
            or row["cases"][0]["output_sha256"] != outputs[rank]
            or not re.fullmatch("[0-9a-f]{64}", row["cases"][1]["output_sha256"])
        ):
            raise ValueError("mixed or incomplete two-step evidence")
        rows.append(row)
    errors = []
    for i, source in enumerate((ref["provenance"], following)):
        records = [
            dict(ref, rank=row["rank"], synthetic=False, provenance=source, cases=[row["cases"][i]])
            for row in rows
        ]
        result = bench.validate("golden", records, ref["binary"])
        if not result["routes_checked"] or not result["cache_rows_checked"]:
            raise ValueError("incomplete step evidence")
        errors.append(max(r["cases"][0]["final_relative_l2"] for r in records))
    return dict(
        status="ADVANCE_REFERENCE_MATCH",
        steps=2,
        ranks=8,
        layers=40,
        capture=True,
        binary=ref["binary"],
        pod=pod,
        pipeline=ref["pipeline"],
        max_final_relative_l2=errors,
        routes_checked=True,
        cache_rows_checked=True,
        trace_verified=False,
        service_verified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "worker", "summary"))
    parser.add_argument("--golden", required=True, type=Path)
    parser.add_argument("--next-case", required=True, type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    ref, outputs = bench.reference(args.golden)
    first, second = Path(os.environ["MEGA_CASE_DIR"]), args.next_case
    if args.mode == "check":
        print(json.dumps(audit.check_pair(first, second, reference=ref)))
    elif not args.folder:
        parser.error("need --folder")
    elif args.mode == "worker":
        worker(first, second, ref, outputs, args.folder)
    else:
        result = summarize(ref, outputs, bench.identity(golden.case(second, 0)), args.folder)
        with (args.folder / "summary.json").open("x") as stream:
            json.dump(result, stream)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
