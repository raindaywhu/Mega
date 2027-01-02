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


def backbone_grid(spec, ahead=True):
    """Expand v9 stage ownership. The external POD epoch protocol needs separate EP8 evidence."""
    expected = dict(
        program="decode40_v9",
        c2=[2, 8, 14],
        c1=20,
        refresh=[24, 28, 32, 36],
        engram=[1, 14],
        layers=40,
        roots=2,
    )
    if spec != expected:
        raise ValueError("unexpected V4.1-Flash layer or root schedule")
    stages = []

    def stage(name, reads=None, writes=(), unit="mix"):
        after = [stages[-1]["id"]] if stages else []
        stages.append(dict(id=name, unit=unit, after=after, reads=reads or {}, writes=list(writes)))
        return name

    prev = blocks = compact = source = selection = None
    for layer in range(40):
        prefix = f"L{layer}."
        prior = {"state": prev, "moe": prev} if layer else {}
        if layer in spec["engram"]:
            if layer == 1 or not ahead:
                lookup = stage(prefix + "lookup", writes=["emb"], unit="AIV")
                if ahead:
                    future = stage("L14.lookup", writes=["emb14"], unit="AIV")
                    stage("L14.engram", {"emb14": future}, ["future"])
                stage(prefix + "engram", {"emb": lookup}, ["proj"])
            slot = "future" if layer == 14 and ahead else "proj"
            mixed = stage(prefix + "inject", {**prior, slot: prefix + "engram"}, ["mixed"], "AIV")
            prior = {"state": prev, "mixed": mixed}
        hc = stage(prefix + "att_hc", prior, ["att", "x"])
        qkv = stage(prefix + "qkv", {"x": hc}, ["q", prefix + "swa"])
        if layer in spec["c2"] or layer == 20 or layer in spec["refresh"]:
            proj = stage(prefix + "project", {"x": hc}, ["proj"])
            fresh = layer <= 20
            if fresh:
                long_slot, key_slot = prefix + "long", prefix + "key"
            pack = stage(
                prefix + "pack",
                {"proj": proj, "q": qkv},
                ["query", long_slot, key_slot] if fresh else ["query"],
                "AIV",
            )
            if fresh:
                source = pack
            args = {"query": pack}
            if layer <= 24:
                args[key_slot] = source
            if layer >= 24:
                args["blocks"] = blocks
            if layer > 24:
                args["compact"] = compact
            score = stage(prefix + "score", args, ["scores", "compact"] if layer == 24 else ["scores"])
            if layer == 24:
                compact = score
            selection = stage(
                prefix + "select",
                {"scores": score, **({"blocks": blocks} if layer > 20 else {})},
                ["selection", "blocks"] if layer == 20 else ["selection"],
                "AIV",
            )
            if layer == 20:
                blocks = selection
        reads = {"q": qkv, prefix + "swa": qkv}
        if layer >= 2:
            reads[long_slot] = source
            reads["selection"] = selection
        flash = stage(prefix + "flash", reads, ["context", "sf"])
        wo = stage(prefix + "wo", {"context": flash, "sf": flash}, ["wo"])
        root = f"pod{layer % spec['roots']}"
        pack = stage(prefix + "expert_hc", {"wo": wo, "att": hc}, ["ffn", "dual", root])
        gate = stage(prefix + "gate", {"dual": pack}, ["routes"])
        prev = stage(prefix + "ep8", {"routes": gate, root: pack, "ffn": pack}, ["state", "moe"])
    stage("collapse", {"state": prev, "moe": prev}, ["history", "output"], "AIV")
    return stages


def v9_scopes(stages, sync=3, ahead=True):
    """One outgoing handoff per stage. PIPE means local ordering only."""
    if sync not in range(4):
        raise ValueError("invalid sync policy")
    scopes = {}
    for i, stage in enumerate(stages):
        name = stage["id"]
        op = name.split(".")[-1]
        indexed = op == "qkv" and stages[i + 1]["id"].endswith(".project")
        if ahead and name == "L1.lookup":
            scope = "pipe"
        elif not sync:
            scope = "grid"
        elif indexed or op == "select" or (ahead and name == "L14.engram"):
            scope = "team"
        elif op in ("flash", "qkv", "project"):
            scope = "grid"
        elif op == "wo":
            scope = "cube"
        elif op == "expert_hc" and sync >= 2:
            scope = "ticket"
        elif op == "ep8":
            scope = "retired" if sync == 3 else "grid"
        elif op == "collapse":
            scope = "tail"
        elif op in ("lookup", "engram", "inject", "att_hc", "pack", "score", "expert_hc", "gate"):
            scope = "vector"
        else:
            raise ValueError("unknown stage " + name)
        scopes[name] = scope
    return scopes


def v9_visibility(stages, scopes, tile_n=64):
    """Causal reachability at stage boundaries, with explicit producer sets.

    A bit denotes completion on one physical core. Every core owns one
    sequential program. Advance other clocks only for a modeled handoff,
    never just because two stages are adjacent in the input list. No EP
    progress, actual cache visibility, or instruction-level timing is modeled.
    """
    if tile_n not in (64, 128):
        raise ValueError("unknown Gate specialization")
    vectors, cubes, cores = range(64), range(64, 96), range(96)
    seen = [0] * 96
    writers = {}
    tickets = 0

    def union(group):
        mask = 0
        for u in group:
            mask |= seen[u]
        return mask

    for i, stage in enumerate(stages):
        name = stage["id"]
        op = name.split(".")[-1]
        scope = scopes[name]
        readers = vectors if stage["unit"] == "AIV" else cores
        for slot, owner in stage["reads"].items():
            produced, base, sources = writers[slot]
            if produced != owner:
                raise ValueError(f"{name}: stale {slot} from {owner}")
            if slot == "dual" and op == "gate":
                # kPipeline=false, group M=4, one N wave, one K split.
                # Each task consumes both 8-row halves of all five K chunks.
                for task in range(4 * (384 // tile_n)):
                    dst = 64 + task
                    for src in range(10 * (task % 4), 10 * (task % 4 + 1)):
                        if scopes[owner] == "ticket":
                            seen[dst] |= seen[src]
                            tickets += 1
                        if not seen[dst] & (1 << (base + src)):
                            raise ValueError(f"{name}: missing stripe {src}")
                continue
            if slot == "selection" and op == "flash" and scopes[owner] == "team":
                for dst in readers:
                    team = dst - 64 if dst >= 64 else dst // 2
                    for row in (team, team + 32):
                        src = 2 * (row % 32) + row // 32
                        if not seen[dst] & (1 << (base + src)):
                            raise ValueError(f"{name}: unpublished row {row}")
                continue
            required = sum(1 << (base + src) for src in sources)
            if any(seen[u] & required != required for u in readers):
                raise ValueError(f"{name}: unpublished {slot} from {owner}")

        # All participants in a phase complete their own work before moving
        # on. Inactive AICs may rendezvous but do not produce vector data.
        base = 96 * i
        for u in cores:
            seen[u] |= 1 << (base + u)
        producers = cubes if op == "wo" else cores if op == "qkv" else vectors
        for slot in stage["writes"]:
            writers[slot] = (name, base, producers)

        if scope in ("grid", "cube", "vector", "retired"):
            # Only the existing POD AIC retirement barrier can witness
            # output stores from *all* AIVs before each local release.
            if scope == "retired" and op != "ep8":
                raise ValueError("POD retirement outside EP")
            sources = {"grid": cores, "cube": cubes, "vector": vectors, "retired": vectors}[scope]
            done = union(sources)
            for u in cores:
                seen[u] |= done
        elif scope == "team":
            for g in range(32):
                local = (2 * g, 2 * g + 1, 64 + g)
                done = union(local)
                for u in local:
                    seen[u] = done
        elif scope not in ("ticket", "pipe", "tail"):
            raise ValueError("unknown scope " + scope)
    return tickets


def verify_backbone(spec):
    from collections import Counter

    stages = backbone_grid(spec)
    # First check conservative storage generations and physical ownership.
    report = verify(expand_grid(stages))
    # Then independently require causal visibility with the actual scopes.
    scopes = v9_scopes(stages)
    counts = Counter(scopes.values())
    report.update(
        scopes=dict(counts),
        cross_team=sum(counts[k] for k in ("grid", "cube", "vector")),
        gate_reads={n: v9_visibility(stages, scopes, n) for n in (64, 128)},
    )
    return report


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
        return {
            entry: verify_backbone(stages) if entry == "mega_backbone40" else verify(expand_grid(stages))
            for entry, stages in jobs["entries"].items()
        }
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
        missing = {dep for dep in deps if dep not in graph}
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
