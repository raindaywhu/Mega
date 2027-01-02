"""Local EP8 metadata diagnostics. No collectives, launch, addresses or route dumps."""

import struct


def count_slot(dst, expert):
    """Proposed B64 count word within one 128-word source slice, CPU model only."""
    if type(dst) is not int or type(expert) is not int or not (0 <= dst < 8 and 0 <= expert < 48):
        raise ValueError("invalid destination or expert")
    # 48 experts per destination, 32 per sender. The boundary falls at
    # 32 on even destinations and 16 on odd ones. Leave 32 unused words
    # between senders and at least 32 before the next source slice.
    word = expert + 16 * (dst & 1)
    return word + (word & 32)


def sector_geometry(base_mod_128, *, isolated):
    """Enumerate one non-LL EP8 layer. Count locations, not traffic or lost writes."""
    if type(base_mod_128) is not int or base_mod_128 not in (0, 32, 64, 96):
        raise ValueError("expected a 32-byte aligned base")
    sectors, addresses, nonempty = {}, set(), {}
    for dst in range(8):
        for source in range(8):
            for expert in range(48):
                slot = count_slot(dst, expert) if isolated else expert
                address = 33024 + base_mod_128 + 512 * source + 4 * slot
                if not 0 <= slot < 128 or (dst, address) in addresses:
                    raise ValueError("count outside source slice or duplicate")
                addresses.add((dst, address))
                sector = dst, address // 128
                sender = source, (48 * dst + expert) // 32
                sectors.setdefault(sector, []).append(sender)
                if synthetic_l0_count(dst, source, expert):
                    nonempty[sector] = nonempty.get(sector, 0) + 1
    shared = [key for key, writers in sectors.items() if len(set(writers)) > 1]
    return dict(
        words=len(addresses),
        sectors=len(sectors),
        sender_sector_pairs=sum(len(set(s)) for s in sectors.values()),
        shared_sectors=len(shared),
        shared_words=sum(len(sectors[key]) for key in shared),
        synthetic_l0_nonempty_shared=sum(nonempty.get(key, 0) for key in shared),
    )


def classify(*, dst, source, local_expert, core):
    """Classify an existing non-LL line-412 observation in the B64 specialization."""
    for value, limit in ((dst, 8), (source, 8), (local_expert, 48), (core, 32)):
        if type(value) is not int or not 0 <= value < limit:
            raise ValueError("invalid count timeout coordinate")
    if local_expert % 32 != core:
        raise ValueError("inconsistent receiver core")
    sender = (48 * dst + local_expert) // 32
    return {
        "remote": source != dst,
        "sender_waits_epoch": sender != 0,
        "receiver_passed_local_epoch_wait": 0 < core < 12,
    }


def synthetic_l0_count(dst, source, expert):
    """Expected count at a validated coordinate of the unmodified synthetic L0 fixture."""
    return 64 if expert < 6 and (source + expert) % 8 == dst else 0


def audit(model):
    """Optional readback of a prepared Backbone40, before any rank launches.

    Call on every rank outside timing, then vote collectively in the caller.
    Does not read payloads, remote memory or UB. Never use after a device error.
    """
    import torch

    rank = model.rank
    if type(rank) is not int or not 0 <= rank < 8 or not model.ready or len(model.roots) not in (2, 40):
        raise ValueError("expected prepared EP8 backbone")
    if model.records.dtype != torch.uint8 or model.records.numel() % 40:
        raise ValueError("bad record shape")
    records = model.records.detach().cpu().reshape(40, -1)
    spans = []
    bindings = []
    for buf, delta in model.roots:
        base = buf.buffer.data_ptr()
        size = buf.buffer.nbytes
        peers = list(buf.handle.buffer_ptrs)
        if (
            size != 299892736
            or len(peers) != 8
            or peers[rank] != base
            or any(type(p) is not int or p <= 0 or p % 32 or p + size > 1 << 64 for p in peers)
        ):
            raise ValueError("invalid POD root or peer table")
        spans.extend((p, p + size) for p in peers)
        if (
            delta.dtype != torch.int64
            or delta.shape != (8,)
            or not delta.is_contiguous()
            or delta.device != buf.buffer.device
            or delta.data_ptr() % 32
            or delta.detach().cpu().tolist() != [p - base for p in peers]
        ):
            raise ValueError("peer delta mismatch")
        bindings.append((base, rank, delta.data_ptr()))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans[:-1], spans[1:], strict=True)):
        raise ValueError("overlapping peer spans")
    # SymBuffer is the first field of ExpertLayer. Ignore four padding bytes.
    # Match the tuple at one consistent aligned position without assuming the
    # byte size of the preceding AttentionPair in the candidate binary.
    sym = struct.Struct("<QI4xQ")
    offset = None
    for layer, row in enumerate(records):
        data = bytes(row.tolist())
        expected = bindings[layer % len(bindings)]
        hits = [i for i in range(0, len(data) - sym.size + 1, 8) if sym.unpack_from(data, i) == expected]
        if len(hits) != 1 or (offset is not None and hits[0] != offset):
            raise ValueError("ambiguous or inconsistent packed SymBuffer")
        offset = hits[0]
    # Count offset 33024 and the 512-byte source stride preserve alignment.
    # The 32-byte ABI check above remains sufficient for the address audit.
    return {
        "roots": len(bindings),
        "peer_deltas": len(spans),
        "records": 40,
        "all_roots_aligned_128": all(start % 128 == 0 for start, _ in spans),
    }


if __name__ == "__main__":
    import json

    for residue in (0, 32, 64, 96):
        print(
            json.dumps(
                dict(
                    scope="host_geometry_only",
                    base_mod_128=residue,
                    original=sector_geometry(residue, isolated=False),
                    isolated=sector_geometry(residue, isolated=True),
                )
            )
        )
