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
    """Expand the fixed stage ownership. The external POD epoch protocol needs separate EP8 evidence."""
    expected = dict(
        program="decode40_v12",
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


# Grid, vector and cube refer to inserted rendezvous only. A scope at a
# consumer can also hide FFTS, or a many-to-one publication in GM.
V10_PROFILES = {
    "v9": (0, 0, 0),
    "q": (1, 0, 0),
    "heads": (2, 0, 0),
    "sf": (2, 64, 0),
    "wv": (2, 32, 0),
    "out": (2, 32, 1),
    "full": (2, 32, 2),
    "wide": (2, 64, 2),
    "single": (1, 32, 2),
    "lean": (1, 64, 1),
}


def v10_scopes(stages, profile):
    q, w, hc = V10_PROFILES[profile]
    scopes = v9_scopes(stages)
    for name, scope in scopes.items():
        op = name.split(".")[-1]
        if q and op == "qkv" and scope == "grid":
            scopes[name] = "heads"
        elif q and op == "project":
            scopes[name] = "vector"
        elif w and op == "flash":
            scopes[name] = "scales"
        elif hc and op == "wo":
            scopes[name] = "cols"
        elif hc == 2 and op == "att_hc" and name != "L0.att_hc":
            scopes[name] = "rows"
    return scopes


def v10_counts(scopes, profile):
    from collections import Counter

    q, w, _ = V10_PROFILES[profile]
    counts = Counter(scopes.values())
    outer = sum(counts[k] for k in ("grid", "cube", "vector"))
    # Compare the same set of affected instructions. Multi-M Wv joins
    # once after storing both M tiles. Single-M joins both K halves.
    wave = q * counts["heads"]
    layers = sum(name.endswith(".wo") for name in scopes)
    transpose = 0 if w else layers
    mid = layers if w == 32 else layers * 2
    # Pinned B64 specializations, capture off. The two HC calls each have
    # one chunk and two epilogue rendezvous. Gate fits in a single wave.
    ops = Counter(name.split(".")[-1] for name in scopes)
    common = dict(
        qkv_internal=3 * ops["qkv"],
        hc_epilogue=2 * (ops["att_hc"] + ops["expert_hc"]),
        gate=ops["gate"],
        payload_retirement=ops["ep8"],
    )
    affected = outer + wave + transpose + mid
    return dict(
        scopes=dict(counts),
        cross_team=outer,
        q_wave=wave,
        flash_transpose=transpose,
        wo_mid=mid,
        affected_collectives=affected,
        unchanged_collectives=common,
        identified_collectives=affected + sum(common.values()),
        # One more FP8 weight pass per layer for M32, excluding scales.
        # Logical load volume, not measured HBM bytes.
        extra_wo_weight_bytes=layers * (8 * 4096 * 1024 + 8192 * 5120) if w == 32 else 0,
        # 28 active N64 tiles, five groups of four K256, eight row writers.
        input_min_ticket_reads=counts["rows"] * ((1280 + 512) // 64) * (5120 // 1024) * (64 // 8),
    )


# Each tuple gives the v10 outer policy and v11 (HC, QKV, Wv) switches.
V11_PROFILES = {
    "lean": ("lean", (0, 0, 0)),
    "hc": ("lean", (1, 0, 0)),
    "rows": ("lean", (2, 0, 0)),
    "qkv": ("lean", (0, 1, 0)),
    "split": ("lean", (0, 2, 0)),
    "dma": ("lean", (0, 0, 2)),
    "wv": ("lean", (0, 0, 1)),
    "merged": ("lean", (1, 1, 0)),
    "balanced": ("lean", (1, 1, 1)),
    "fine": ("lean", (2, 2, 1)),
    "m32": ("full", (0, 0, 0)),
}


def v11_counts(stages, profile):
    outer, (hc, qkv, wv) = V11_PROFILES[profile]
    report = v10_counts(v10_scopes(stages, outer), outer)
    internal = report.pop("unchanged_collectives")
    calls = internal["hc_epilogue"] // 2
    layers = internal["qkv_internal"] // 3
    if (calls, layers) != (80, 40):
        raise ValueError("unexpected B64 layer geometry")
    row_calls = calls - 1 if hc == 2 else 0
    if hc:
        internal["hc_epilogue"] = calls - row_calls  # L0 attention orders the reset
    internal["qkv_internal"] = layers * (3 - qkv)
    # First-hit loads only. Retries, fences and local ACKs are not free.
    report.update(
        internal=internal,
        identified_collectives=report["affected_collectives"] + sum(internal.values()),
        hc_min_ticket_reads=row_calls * (40 + 8) * 8,
        qkv_min_ticket_reads=layers * (20 + 8 + 62) if qkv == 2 else 0,
        hc_ticket_writes=row_calls * 64,
        qkv_ticket_writes=layers * 30 if qkv == 2 else 0,
        wv_mad_per_core=128 if wv == 1 or outer == "full" else 64,
        wv_weight_passes=2 if outer == "full" else 1,
        wv_pre_tail_mad=4 if wv == 1 else (64 if outer == "full" else 0),
        wv_l0b_bytes=65536 if wv == 1 else 32768,
    )
    return report


# Reuse a complete v11 policy; these switches change only the three inner
# edges. The runner imports the same table as the binary receipt checker.
V12_PROFILES = {
    "base": ("balanced", (0, 0, 0)),
    "merged": ("balanced", (1, 0, 0)),
    "range": ("balanced", (2, 0, 0)),
    "stripe": ("balanced", (0, 1, 0)),
    "compact": ("balanced", (0, 2, 0)),
    "lead2": ("balanced", (0, 0, 2)),
    "lead4": ("balanced", (0, 0, 4)),
    "both": ("balanced", (2, 1, 0)),
    "pipe": ("balanced", (2, 1, 4)),
    "wide": ("balanced", (2, 2, 4)),
    "m64": ("merged", (0, 0, 0)),
    "direct": ("merged", (2, 1, 0)),
    "fine0": ("fine", (0, 0, 0)),
    "fine": ("fine", (2, 1, 4)),
}


def v12_counts(stages, profile):
    base, (wo, qa, lead) = V12_PROFILES[profile]
    report = v11_counts(stages, base)
    layers, teams = 40, 32
    if report["wo_mid"] != layers * 2 or report["wv_weight_passes"] != 1:
        raise ValueError("v12 needs the single-pass B64 schedule")
    if lead and V11_PROFILES[base][1][2] != 1:
        raise ValueError("need the M32x2 inner loop")
    # Prove exactly the ready interval for every cyclic start, including
    # wrap-around. No receiver may deduce that a later K tile is ready.
    spans = (1, 2, 4, 8, 16)
    owners = [{i} for i in range(teams)]
    for d in spans:
        assert all(len(s) == d for s in owners)
        owners = [s | owners[(c + d) % teams] for c, s in enumerate(owners)]
        for c, s in enumerate(owners):
            assert s == {(c + x) % teams for x in range(2 * d)}
    report["wo_mid"] -= wo * layers
    report["affected_collectives"] -= wo * layers
    if qa:
        report["internal"]["qkv_internal"] -= layers
    report["identified_collectives"] = report["affected_collectives"] + sum(report["internal"].values())
    # GM polling: only successful loads. Includes the 7 peers, excluding
    # the stripe leader's own store. In compact mode four M16 writers suffice.
    mid = layers * teams * len(spans) if wo == 2 else 0
    q_reads = layers * 2 * (4 * teams + (28 if qa == 1 else 0)) if qa else 0
    q_writes = layers * 2 * (4 + (32 if qa == 1 else 0)) if qa else 0
    report.update(
        wo_prefix_steps=list(spans) if wo == 2 else [],
        wo_min_ticket_reads=mid,
        wo_ticket_writes=mid,
        qa_min_ticket_reads=q_reads,
        qa_ticket_writes=q_writes,
        qa_first_k_mads=4 if qa else 0,
        v12_added_min_reads=mid + q_reads,
        v12_added_writes=mid + q_writes,
        wv_pre_tail_mad=4 * lead if lead else report["wv_pre_tail_mad"],
        wv_l1_b_loads_per_core=64 + 4 * lead,
        extra_wv_l1_b_bytes=layers * teams * lead * 256 * 256,
        extra_wv_l1_mx_bytes=layers * teams * lead * 256 * 4 * 2,
    )
    return report


def v9_visibility(stages, scopes, tile_n=64, profile="v9"):
    """Causal reachability at stage boundaries, with explicit producer sets.

    A bit denotes completion on one physical core. Every core owns one
    sequential program. Advance other clocks only for a modeled handoff,
    never just because two stages are adjacent in the input list. No EP
    progress, actual cache visibility, or instruction-level timing is modeled.
    """
    if tile_n not in (64, 128):
        raise ValueError("unknown Gate specialization")
    q, w, _ = V10_PROFILES[profile]
    if profile != "v9" and scopes != v10_scopes(stages, profile):
        raise ValueError("unexpected v10 edge or missing publication")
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
            if op == "qkv" and slot == "x" and scopes[owner] == "rows":
                # 28/32 AICs actually project 1792 columns. Each reads all
                # M8 producers, but only the current K1024 slice at a time.
                for k in range(5):
                    deps = union(range(k, 40, 5))
                    for c in range(64, 92):
                        seen[c] |= deps
                # Existing QKV down-projection FIX 0 + local ready. Every
                # team's input handoff precedes that FFTS arrival.
                done = union(cubes)
                for u in cores:
                    seen[u] |= done
                continue
            if op == "flash" and scopes[owner] == "heads":
                if slot == "q":
                    # Q is read only by Cube. The two job loads share the
                    # first job's acquisition of all 32 head producers.
                    done = union(cubes)
                    for c in cubes:
                        seen[c] |= done
                elif slot.endswith(".swa"):
                    for v in vectors:
                        if not seen[v] & (1 << (base + (v | 1))):
                            raise ValueError(f"{name}: unpublished local SWA")
                else:
                    raise ValueError(f"{name}: unexpected local read")
                continue
            if op == "wo" and scopes[owner] == "scales":
                # Each transposer takes 16 independent AIV publications.
                # All 32 AICs eventually read every row, in M-tile order.
                for start in range(0, 64, w):
                    for row in range(start, start + w, 16):
                        group = union(range(row, row + 16))
                        for c in cubes:
                            seen[c] |= group
                continue
            if op == "expert_hc" and slot == "wo" and scopes[owner] == "cols":
                for v in vectors:
                    first = 64 + 4 * (v // 8)
                    seen[v] |= union(range(first, first + 4))
                continue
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
                    for row in (2 * team, 2 * team + 1) if q or w else (team, team + 32):
                        src = row if q or w else 2 * (row % 32) + row // 32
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
        elif scope in ("team", "heads", "rows", "scales", "cols"):
            for g in range(32):
                local = (2 * g, 2 * g + 1, 64 + g)
                done = union(local)
                for u in local:
                    seen[u] = done
        elif scope not in ("ticket", "pipe", "tail"):
            raise ValueError("unknown scope " + scope)
    return tickets


def verify_backbone(spec, profile="v12-pipe"):

    stages = backbone_grid(spec)
    # First check conservative storage generations and physical ownership.
    report = verify(expand_grid(stages))
    # Then independently require causal visibility with the actual scopes.
    variant = profile.removeprefix("v11-") if profile.startswith("v11-") else None
    v12 = profile.removeprefix("v12-") if profile.startswith("v12-") else None
    if v12:
        variant = V12_PROFILES[v12][0]
    outer = V11_PROFILES[variant][0] if variant else profile
    scopes = v10_scopes(stages, outer)
    report.update(
        profile=profile,
        **(
            v12_counts(stages, v12)
            if v12
            else v11_counts(stages, variant)
            if variant
            else v10_counts(scopes, outer)
        ),
        gate_reads={n: v9_visibility(stages, scopes, n, outer) for n in (64, 128)},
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

    plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report = verify(plan)
    if len(sys.argv) > 2:
        report["mega_backbone40"] = verify_backbone(plan["entries"]["mega_backbone40"], sys.argv[2])
    print(json.dumps(report))
