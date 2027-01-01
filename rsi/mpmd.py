"""Static check of an expanded window of the MPMD plan, independent of timings.

One record per physical compute interval. 'after' lists actual dependencies,
not one convenient topological ordering. reads maps a shared slot to the job
that produced its expected generation. Slots are globally named across ranks.
Inputs and immutable weights do not need a slot. DMA completion and visibility
must be represented by real edges and checked separately on hardware.
"""

import graphlib
import json
from pathlib import Path


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def expand_grid(stages):
    """Expand one rank's explicit grid joins without assuming list order.

    All participants read the declared generations. The last AIV0 fence
    publishes the whole stage after every participant has joined. This models
    an ownership boundary, not the hardware duration of barrier instructions.
    """
    if not isinstance(stages, list) or not stages:
        raise ValueError("empty grid")
    jobs = []
    names = set()
    for stage in stages:
        if (
            not isinstance(stage, dict)
            or set(stage) - {"id", "unit", "after", "reads", "writes"}
            or not _name(stage.get("id"))
            or "/" in stage["id"]
            or stage.get("unit") not in ("AIV", "mix")
            or not isinstance(stage.get("after"), list)
        ):
            raise ValueError("invalid grid stage")
        names.add(stage["id"])
    for stage in stages:
        name = stage["id"]
        if any(not _name(x) or x not in names for x in stage["after"]):
            raise ValueError("grid dependency must name a stage completion")
        participants = []
        for unit, count in (("AIV", 64), ("AIC", 32 if stage["unit"] == "mix" else 0)):
            for core in range(count):
                ident = f"{name}/{unit}{core}"
                participants.append(ident)
                jobs.append(
                    dict(
                        id=ident,
                        rank=0,
                        unit=unit,
                        core=core,
                        after=stage["after"],
                        reads=stage.get("reads", {}),
                    )
                )
        jobs.append(
            dict(id=name, rank=0, unit="AIV", core=0, after=participants, writes=stage.get("writes", []))
        )
    return jobs


def verify(jobs):
    if isinstance(jobs, dict):
        if (
            set(jobs) != {"format", "entries"}
            or jobs["format"] != "grid32-v1"
            or not isinstance(jobs["entries"], dict)
            or not jobs["entries"]
            or not all(map(_name, jobs["entries"]))
        ):
            raise ValueError("invalid grid plan")
        return {entry: verify(expand_grid(stages)) for entry, stages in jobs["entries"].items()}
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("provide a nonempty MPMD job list")
    graph, by_id = {}, {}
    for job in jobs:
        if not isinstance(job, dict) or not _name(job.get("id")):
            raise ValueError("invalid MPMD job")
        name = job["id"]
        if name in graph:
            raise ValueError(f"duplicate job {name}")
        if job.get("unit") not in ("AIC", "AIV") or any(
            type(job.get(k)) is not int or job[k] < 0 for k in ("rank", "core")
        ):
            raise ValueError(f"{name}: require rank, AIC/AIV and physical core number")
        for key in ("after", "writes"):
            values = job.get(key, [])
            if (
                not isinstance(values, list)
                or not all(map(_name, values))
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"{name}: invalid {key}")
        reads = job.get("reads", {})
        if not isinstance(reads, dict) or not all(_name(k) and _name(v) for k, v in reads.items()):
            raise ValueError(f"{name}: reads must map slots to producing jobs")
        graph[name] = job.get("after", [])
        by_id[name] = job
    for name, deps in graph.items():
        missing = set(deps) - graph.keys()
        if missing:
            raise ValueError(f"{name}: unknown dependencies {sorted(missing)}")
    try:
        order = list(graphlib.TopologicalSorter(graph).static_order())
    except graphlib.CycleError as exc:
        raise ValueError(f"cyclic dependency {exc.args[1]}") from exc

    # Bit sets keep transitive reachability compact. An explicit path is
    # required even when a particular sorting would happen to serialize jobs.
    bit = {name: 1 << i for i, name in enumerate(order)}
    ancestors, owners, writers, readers = {}, {}, {}, {}
    for name in order:
        job = by_id[name]
        before = 0
        for parent in graph[name]:
            before |= ancestors[parent] | bit[parent]
        ancestors[name] = before
        resource = job["rank"], job["unit"], job["core"]
        prev = owners.get(resource)
        if prev is not None and not before & bit[prev]:
            raise ValueError(f"contention {resource}: unordered {prev} and {name}")
        owners[resource] = name
        for slot, producer in job.get("reads", {}).items():
            if writers.get(slot) != producer or not before & bit[producer]:
                raise ValueError(f"{name}: stale or unpublished {slot} from {producer}")
            readers[slot] |= bit[name]
        for slot in job.get("writes", []):
            old = writers.get(slot)
            if old is not None and (bit[old] | readers[slot]) & ~(before | bit[name]):
                raise ValueError(f"{name}: premature reuse of {slot} after {old}")
            writers[slot] = name
            readers[slot] = 0
    return dict(jobs=len(order), physical_units=len(owners), slots=len(writers))


if __name__ == "__main__":
    import sys

    print(json.dumps(verify(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))))
