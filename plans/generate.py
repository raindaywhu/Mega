"""Lower five finite schedules to straight-line C++ statements inside a pair loop."""

import argparse
from pathlib import Path

# Q = score, F = softmax, P = product, U = online update.
# V1 walks the same physical slot list, ahead by a bounded number of tiles.
PLANS = (
    ("serial", 1, True, False, "Q0 P0 Q1 P1", "F0 U0 F1 U1"),
    ("paired", 2, True, False, "Q0 Q1 P0 P1", "F0 F1 U0 U1"),
    ("lookahead", 3, True, False, "Q0 Q1 P0 P1", "F0 F1 U0 U1"),
    ("streamed", 3, False, False, "Q0 Q1 P0 P1", "F0 F1 U0 U1"),
    ("pingpong", 3, False, True, "Q0 Q1 P0 P1", "F0 F1 U0 U1"),
)
HEADER = Path(__file__).resolve().parents[1] / "csrc" / "plans.inc"

# Ownership of logical jobs in one resident 1C2V team. Distinct slots are
# storage, never extra compute engines. DMA issue/completion is finer grained
# than this graph and must be checked separately with the device trace.
EXCLUSIVE = {"AIC": "QP", "AIV0": "FU", "AIV1": "G"}


def check_exclusive(edges, extra=None):
    """Require a real order between every pair of users of an exclusive resource.

    An arbitrary topological sort would silently serialize independent jobs.
    Instead use transitive predecessors, without inserting any new wait edges.
    Optional groups name additional exclusive resources, e.g. a scratch slot.
    """
    owners = dict(EXCLUSIVE)
    for resource, ops in (extra or {}).items():
        if resource in owners or not ops or set(ops) - set("GQFPU"):
            raise ValueError(f"invalid exclusive resource {resource}")
        owners[resource] = ops
    before = {}
    users = {name: [] for name in owners}
    remaining = set(edges)
    while remaining:
        ready = sorted(k for k in remaining if edges[k] <= before.keys())
        if not ready:
            raise ValueError("deadlocked static schedule")
        for node in ready:
            prev = set(edges[node])
            for immediate in edges[node]:
                prev.update(before[immediate])
            op, tile = node
            if not any(op in ops for ops in EXCLUSIVE.values()):
                raise ValueError(f"unassigned job {op}")
            for name, ops in owners.items():
                if op not in ops:
                    continue
                # All earlier users already form a chain, so testing its tail
                # proves order with every earlier user by transitivity.
                if users[name] and users[name][-1] not in prev:
                    a, b = users[name][-1]
                    raise ValueError(f"{name} contention: no order between {a}{b} and {op}{tile}")
                users[name].append(node)
            before[node] = prev
            remaining.remove(node)
    return users


def verify(depth, cube, vec, rounds, drain=True, *, extra_exclusive=None, dual=False):
    """Prove acyclicity of a finite expansion including L1 reuse and pair drain."""
    if sorted(cube.split()) != ["P0", "P1", "Q0", "Q1"] or sorted(vec.split()) != ["F0", "F1", "U0", "U1"]:
        raise ValueError("missing or duplicate operation")
    if rounds < 1 or depth not in (1, 2, 3) or vec.split().index("U0") > vec.split().index("U1"):
        raise ValueError("invalid storage depth or update order")
    # In H64 one iteration runs two 32-head halves of the SAME KV tile.
    # Only Q0 waits for FILLED. The second PV returns the single RELEASED
    # credit, and F1 reuses F0's mask. Never infer ordering from the role labels.
    halves = 2 if dual else 1
    if dual and any(
        seq.index(a) > seq.index(b)
        for seq, a, b in ((cube, "Q0", "Q1"), (cube, "P0", "P1"), (vec, "F0", "F1"))
    ):
        raise ValueError("dual requires ordered halves for fill, release and mask")
    edges = {}
    for page in range(2 * rounds // halves):
        edges["G", page] = {("G", page - 1)} if page else set()
        if page >= depth:
            last_reader = (page - depth + 1) * halves - 1
            edges["G", page].add(("P", last_reader))
    for i in range(2 * rounds):
        edges["Q", i] = {("G", i // halves)} if i % halves == 0 else set()
        for a, b in zip("QFP", "FPU", strict=True):
            edges[b, i] = {(a, i)}
    for seq in (cube, vec):
        previous = None
        for r in range(rounds):
            for op in seq.split():
                key = (op[0], 2 * r + int(op[1]))
                if previous:
                    edges[key].add(previous)
                previous = key
            if drain and r + 1 < rounds:
                edges["Q", 2 * r + 2].add(("U", 2 * r + 1))
    # Reuse must already be ordered by program order or a real event.
    # Do not silently add an edge that the generated code never enforces.
    for i in range(2, 2 * rounds):
        for write, read in (("Q", "F"), ("F", "P"), ("P", "U")):
            seen, todo = set(), [(write, i)]
            while todo:
                node = todo.pop()
                if node not in seen:
                    seen.add(node)
                    todo.extend(edges[node])
            if (read, i - 2) not in seen:
                raise ValueError(f"{write} overwrites a live slot")
    return check_exclusive(edges, extra_exclusive)


def generate():
    lines = ["// Generated by plans/generate.py. Keep in sync with the C ABI.", "#pragma once"]
    for idx, (name, depth, drain, ping, cube, vec) in enumerate(PLANS):
        for r in (1, 2, 3, 7, 17):
            verify(depth, cube, vec, r, drain)
            verify(depth, cube, vec, r, drain, dual=True)
        lines += [
            f"// {name}:  AIC {cube} | AIV0 {vec} | AIV1 gather, depth {depth}",
            f"struct Plan{idx} {{",
            f"    static constexpr unsigned depth = {depth};",
            f"    static constexpr bool ping = {str(ping).lower()};",
            f"    static constexpr bool drain = {str(drain).lower()};",
            "    template<unsigned Rows>",
            "    __aicore__ static inline void issue(unsigned i, unsigned count) {",
        ]
        for op, slot in cube.split():
            fn = "score_tile" if op == "Q" else "value_tile"
            lines.append(f"        {fn}<{slot}, depth, Rows, ping>(i + {slot}, count);")
        lines += [
            "    }",
            "    template<unsigned Rows>",
            "    __aicore__ static inline void consume(VectorContext<Rows>& v, unsigned i, unsigned count) {",
        ]
        for op, slot in vec.split():
            fn = "normalize" if op == "F" else "accumulate"
            lines.append(f"        v.template {fn}<{slot}>(i + {slot}, count);")
        lines += ["    }", "};"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--show-roles", action="store_true", help="print logical order for two tile pairs")
    args = parser.parse_args()
    rendered = generate()
    if args.show_roles:
        for name, depth, drain, _, cube, vec in PLANS:
            for dual in (False, True):
                print(name, "H64 dual" if dual else "single")
                for role, jobs in verify(depth, cube, vec, 2, drain, dual=dual).items():
                    print(" ", role, " ".join(f"{op}{i}" for op, i in jobs))
    if args.check:
        if HEADER.read_text() != rendered:
            raise SystemExit("stale csrc/plans.inc")
    elif not args.show_roles:
        HEADER.write_text(rendered)
