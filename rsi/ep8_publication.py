"""Host-only checks for fresh, completed synthetic L0 producer diagnostics.

No addresses, mappings, device access or route export. The caller must establish
peer completion separately. Never read a failed or still active device context.
"""

from collections import Counter, defaultdict

from rsi.check_ep8_counts import synthetic_l0_count

ARRIVAL = 1 << 24
BANK = 1024


def _words(values, length, low, high):
    if len(values) != length or any(type(v) is not int or not low <= v <= high for v in values):
        raise ValueError("invalid host snapshot")


def _rank(rank, before, after, markers, root_mod_128):
    if type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("invalid rank")
    if type(root_mod_128) is not int or root_mod_128 not in (0, 32, 64, 96):
        raise ValueError("invalid root alignment")
    _words(before, 2 * BANK, 0, 0xFFFFFFFF)
    if any(before):
        raise ValueError("requires a fresh zeroed count region")
    _words(after, 2 * BANK, 0, 0xFFFFFFFF)
    _words(markers, 384, -1, 1)
    if 0 in markers:
        raise ValueError("expected -1 sentinel or 1 for each issuing thread")

    # Markers describe the local source, counts the local destination. Their
    # indices are not interchangeable. Never infer remote delivery from a mark.
    tally = Counter(
        aligned_roots=int(root_mod_128 == 0),
        issued=markers.count(1),
        complete_senders=sum(all(m == 1 for m in markers[i : i + 32]) for i in range(0, 384, 32)),
        spare_changed=sum(v != 0 for v in after[BANK:]),
        padding_changed=sum(v != 0 for i, v in enumerate(after[:BANK]) if i % 128 >= 48),
        empty_ok=0,
        loaded_ok=0,
        single_words=0,
        single_missing=0,
        single_wrong=0,
        shared_words=0,
        shared_missing=0,
        shared_wrong=0,
    )
    sectors = defaultdict(set)
    slots = []
    for source in range(8):
        for expert in range(48):
            slot = source * 128 + expert
            sector = (33024 + root_mod_128 + 4 * slot) // 128
            sectors[sector].add((source, (48 * rank + expert) // 32))
            slots.append((sector, slot, synthetic_l0_count(rank, source, expert)))
    for sector, slot, n in slots:
        group = "shared" if len(sectors[sector]) > 1 else "single"
        tally[group + "_words"] += 1
        if after[slot] == (ARRIVAL | n):
            tally["loaded_ok" if n else "empty_ok"] += 1
        else:
            tally[group + ("_missing" if after[slot] == 0 else "_wrong")] += 1
    return tally


def summarize(snapshots, *, peers_complete):
    """Reduce eight local CPU tuples from one run to aggregate diagnostics.

    Each tuple holds (rank, before, after, markers, root_mod_128). Counts are
    flat unsigned host integers for both 1024-word banks. Source markers are
    in logical core x lane order (12 x 32), initialized to -1 then written 1.
    """
    if peers_complete is not True:
        raise ValueError("cross-rank completion unconfirmed")
    seen = set()
    total = Counter()
    for row in snapshots:
        tally = _rank(*row)
        if row[0] in seen:
            raise ValueError("duplicate rank")
        seen.add(row[0])
        total.update(tally)
    if len(seen) != 8:
        raise ValueError("need eight ranks from one diagnostic")
    ok = (
        total["complete_senders"] == 96
        and total["issued"] == 3072
        and total["empty_ok"] == 3024
        and total["loaded_ok"] == 48
        and total["spare_changed"] == total["padding_changed"] == 0
    )
    return dict(scope="synthetic_l0_producer_only", ok=ok, **total)
