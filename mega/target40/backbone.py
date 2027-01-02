"""One B64 decode step, V4.1-Flash. All tensor allocation and admission are outside launch."""

import ctypes as ct
from functools import lru_cache
from itertools import groupby

import torch

from .attention import AttentionV7
from .kv import B, score_partition

BF, I32, U, F, S = torch.bfloat16, torch.int32, torch.uint8, torch.float32, torch.int16
C2 = (2, 8, 14)
BANKS = (*C2, 20)
INDEXED = (*BANKS, 24, 28, 32, 36)
ENGRAM = (1, 14)
ATT = ("wa", "wa_sf", "wb", "wb_sf", "qw", "kw", "sink", "wv", "wv_sf", "o", "o_sf")
HC = dict(fn=(F, 24, 20480), scales=(F, 3), bases=(F, 24), gamma=(BF, 5120))
EXPERT = dict(router=(BF, 384, 5120), bias=(F, 384))
POD = []
for shared in (False, True):
    for n, k in ((4608, 5120), (5120, 2304)):
        dims = (() if shared else (48,)) + (n // 256,)
        POD.extend(
            [
                (torch.float8_e4m3fn if shared else torch.int8, *dims, 256, k if shared else k // 2),
                (S, *dims, k // 64, 256),
            ]
        )
EXT = dict(
    blocks=(I32, B, 2048),
    valid=(I32, B),
    starts=(I32, B, 2048),
    mapping=(S, B, 2048),
    splits=(I32, 128 + 64 * 32 * 10),
    compact=(U, B, 16384, 68),
    row_sf=(S, B, 32, 2),
    history=(I32, B, 3),
    factors=(torch.int64, 4),
    moduli=(I32, 24),
    origins=(I32, 24),
    tags=(I32, 4096),
    codes=(torch.int8, 4096, 256),
    scales=(F, 4096, 8),
    mask=(I32, B),
    error=(I32, 2, B, 24),
    emb=(BF, B, 6144),
    eproj=(F, B, 25600),
    qk=(F, 4, 5120),
    material=(BF, B, 4, 5120),
    final_weight=(BF, 5120),
    result=(BF, B, 5120),
    token=(I32, B),
    packed_mx=(I32, 8),
    emb_sf=(S, 96, 64),
    proj_sf=(S, 16),
)
CPU = torch.device("cpu")


def check(x, spec, key, device=CPU):
    dt, *shape = spec
    if (
        not isinstance(x, torch.Tensor)
        or x.device != device
        or x.dtype != dt
        or list(x.shape) != shape
        or not x.is_contiguous()
    ):
        raise ValueError(f"{key} must be contiguous {dt} {shape} on {device}")
    return x


def sparse_metadata(lengths, *, paired=True):
    """Plan FIRST/REUSE at 512-token granularity, including the padded final tile.

    DeepGEMM directs query bits 0/1 to Vector 0 and bits 2/3 to Vector 1.
    Interleave independent tiles, never combine different rows into one MAD.
    Each team has exactly one contiguous interval and an empty second range.
    """
    if isinstance(lengths, int):
        lengths = [lengths] * B
    if len(lengths) != B or any(type(n) is not int or not 1 <= n <= 524288 for n in lengths):
        raise ValueError("invalid C1 extent")
    counts = tuple(min(32, (n + 511) // 512) for n in lengths)
    return _sparse_plan(counts, paired).clone()


@lru_cache(maxsize=16)
def _sparse_plan(counts, paired):
    if not paired:
        # Original padded 1Q schedule for on-board A/B.
        n = max(counts)
        data = [v for b in range(B) for v in (b * n, (b + 1) * n)]
        for b in range(B):
            for j in range(n):
                control = 1 | (64 << 4) | (1 << 11) | ((j == 0) << 14) | ((j + 1 == n) << 15)
                data.extend([b * 256 + j * 8, control, b, n, j * 64, 0, (512 << 16) + j * 512, 0, 0, 0])
        return torch.tensor(data, dtype=I32)

    tiles = [
        (base, q, j)
        for base in range(0, B, 4)
        for j in range(max(counts[base : base + 4]))
        for q in (0, 2, 1, 3)
        if j < counts[base + q]
    ]
    header, data = [], []
    for team in range(32):
        lo, hi = len(tiles) * team // 32, len(tiles) * (team + 1) // 32
        header.extend([lo, hi, hi, hi])
        # A team may start/end inside a QBlock or cross multiple QBlocks.
        # Its UB logits are indexed relative to each local output begin.
        for base, members in groupby(tiles[lo:hi], key=lambda x: x[0]):
            block = list(members)
            ranges = [0] * 4
            for _, q, j in block:
                if not ranges[q]:
                    ranges[q] = j * 512
                ranges[q] += 512 << 16
            for i, (_, q, j) in enumerate(block):
                ctl = (1 << q) | (64 << 4) | (4 << 11) | ((i == 0) << 14) | ((i + 1 == len(block)) << 15)
                # The single-query VF uses the LOW word even for mask=2.
                # Each Vector preloads two 2048-entry mapping rows.
                maps = [0, 0]
                maps[q // 2] = (q % 2) * 2048 + j * 64
                data.extend([(base + q) * 256 + j * 8, ctl, base, len(block), *maps, *ranges])
    return torch.tensor(header + data, dtype=I32)


def admission(token, history, mask, table):
    """Compute required raw row IDs and open-addressed slots before any rank enters POD."""
    for k, x in dict(token=token, history=history, mask=mask).items():
        check(x, EXT[k], k)
    factors, moduli, origins = (check(table[k], EXT[k], k) for k in ("factors", "moduli", "origins"))
    if (history < 0).any() or (token < 0).any() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("invalid compressed ids or mask")
    if (moduli <= 0).any() or (origins < 0).any() or (moduli.long() + origins > 2**31 - 1).any():
        raise ValueError("bad Engram bucket range")
    seq = torch.cat([token[:, None], history], 1).long()
    if any(
        v < 1 or v % 2 != 1 or v * int(seq[:, j].max()) >= 2**63 for j, v in enumerate(factors.tolist())
    ):
        raise ValueError("invalid or overflowing Engram multiplier")
    products = seq * factors
    x = products[:, 0]
    keys = []
    for j in range(1, 4):
        x = x ^ products[:, j]
        keys.append(x)
    ids = torch.stack(keys, 1).repeat_interleave(8, 1) % moduli + origins
    tags = [-1] * 4096
    slots = []
    unique = ids[mask == 0].unique(sorted=True)
    for i in unique.tolist():
        p = ((i * 2654435761) & 0xFFFFFFFF) >> 20
        while tags[p] != -1:
            p = (p + 1) & 4095
        tags[p] = i
        slots.append(p)
    return torch.tensor(tags, dtype=I32), torch.tensor(slots, dtype=torch.long), unique


def _raw_rows(table, ids):
    # Loader receives sorted unique local table row IDs. Check the returned IDs,
    # including their order. Missing rows must not silently become zero vectors.
    got, codes, scales = table["fetch"](ids.clone())
    if not torch.equal(check(got, (torch.long, len(ids)), "ids"), ids):
        raise ValueError("missing or reordered Engram rows")
    packed = "projection_sf" in table
    if packed:
        check(codes, (torch.float8_e4m3fn, len(ids), 256), "MXFP8 codes")
        check(scales, (S, len(ids), 4), "UE8M0 pairs")
        if (scales.view(U) == 255).any() or ((codes.view(U) & 127) == 127).any():
            raise ValueError("nonfinite Engram MXFP8")
        codes = codes.view(torch.int8)
    else:
        check(codes, (torch.int8, len(ids), 256), "codes")
        check(scales, (F, len(ids), 8), "scales")
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("invalid Engram scales")
    return codes, scales


class EngramWindow:
    """Two bounded CPU row banks per immutable layer table, reset at prepare.

    Hash probes still check full IDs on device. Their second int32 plane
    translates the 4096 open-address slots to a dense payload prefix.
    """

    capacity = B * 24

    def __init__(self, table):
        self.table = table
        self.packed = "projection_sf" in table
        self.codes = torch.empty(2, self.capacity, 256, dtype=torch.int8)
        self.scales = torch.empty(2, self.capacity, 4 if self.packed else 8, dtype=S if self.packed else F)
        self.ids = torch.empty(0, dtype=torch.long)
        self.active = 0
        self.hits = self.fetched = 0

    def load(self, token, history, mask, device, dst=None):
        tags, slots, ids = admission(token, history, mask, self.table)
        prev, cur = self.active, self.active ^ 1
        n = len(ids)
        at = torch.searchsorted(self.ids, ids)
        hit = torch.zeros(n, dtype=torch.bool)
        if len(self.ids):
            hit = (at < len(self.ids)) & (self.ids[at.clamp_max(len(self.ids) - 1)] == ids)
        if hit.any():
            self.codes[cur, hit.nonzero().flatten()] = self.codes[prev, at[hit]]
            self.scales[cur, hit.nonzero().flatten()] = self.scales[prev, at[hit]]
        if (~hit).any():
            codes, scales = _raw_rows(self.table, ids[~hit])
            pos = (~hit).nonzero().flatten()
            self.codes[cur].index_copy_(0, pos, codes)
            self.scales[cur].index_copy_(0, pos, scales)
        mapping = torch.full_like(tags, -1)
        mapping[slots] = torch.arange(n, dtype=I32)
        metadata = torch.tensor([int(self.packed), 1, n, 0, 0, 0, 0, 0], dtype=I32)
        if dst is None:
            dst = {k: self.table[k].to(device) for k in ("factors", "moduli", "origins")}
            dst.update(
                tags=torch.empty(8192, dtype=I32, device=device),
                codes=torch.empty_like(self.codes[0], device=device),
                scales=torch.empty_like(self.scales[0], device=device),
                packed_mx=torch.empty_like(metadata, device=device),
            )
        # Synchronous source lifetime. Do not copy padding or make the previous
        # prefix reachable after a shorter or fully masked step.
        if n:
            dst["codes"][:n].copy_(self.codes[cur, :n])
            dst["scales"][:n].copy_(self.scales[cur, :n])
        dst["tags"].copy_(torch.cat((tags, mapping)))
        dst["packed_mx"].copy_(metadata)
        self.active, self.ids = cur, ids
        self.hits = int(hit.sum())
        self.fetched = n - self.hits
        return dst


def cached_rows(token, history, mask, table, device):
    tags, slots, ids = admission(token, history, mask, table)
    codes, scales = _raw_rows(table, ids)
    packed = "projection_sf" in table
    data = {k: table[k] for k in ("factors", "moduli", "origins")}
    data.update(
        tags=tags,
        codes=torch.zeros(4096, 256, dtype=torch.int8).index_copy_(0, slots, codes),
        scales=torch.zeros(4096, scales.size(1), dtype=scales.dtype).index_copy_(0, slots, scales),
        packed_mx=torch.tensor([int(packed), 0, 4096, 0, 0, 0, 0, 0], dtype=I32),
    )
    return {k: x.to(device) for k, x in data.items()}


def bank(layer):
    # L0/1 supply a valid but disabled long-cache binding. Starting at L2,
    # each producer and its consumers must use the SAME independent bank.
    if not 0 <= layer < 40:
        raise ValueError("invalid backbone layer")
    return max((src for src in BANKS if src <= layer), default=2)


def alloc(spec, device):
    return {k: torch.empty(shape, dtype=dt, device=device) for k, (dt, *shape) in spec.items()}


class Backbone40:
    """Own KV, SWA, scratch, descriptor records and references until completion.

    Fill caches (including the C2 rings) before prepare. Only metadata and
    admission change each step. No cache ownership transfer across streams.
    """

    def __init__(
        self, *, pages, device, rank, library="build/backbone40.so", capture=False, paired=True, window=True
    ):
        if not 0 <= rank < 8:
            raise ValueError("bad EP8 rank")
        self.rank = rank
        self.paired = paired
        self.window = window
        self.base = base = AttentionV7(
            device=device, pages=pages, library=library, padding=(0, 0, 0), reserve_scores=True
        )
        self.device = d = base.device
        self.lib = lib = base.lib
        ptr, num = ct.c_void_p, ct.c_uint
        lib.mega_record_bytes.restype = num
        lib.mega_pack40.argtypes = [ptr, num, num, num, num, ptr, num]
        lib.mega_backbone40.argtypes = [ptr, num, ptr, num, ptr]
        self.ready = False
        self._pending = self._can_advance = False
        self._split_key = None
        self.rotations = torch.empty(40, B, 64, dtype=F, device=d)
        self.pages = pages
        self.stride = (pages + 7) // 8 * 512
        self.t = base.data.copy()
        if self.stride != base.stride:
            self.t["logits"] = torch.empty(B, self.stride, dtype=BF, device=d)
        self.ext = alloc(EXT, d)
        # L14 projection can run at L1. Keep the two lookup destinations
        # and both projection lifetimes disjoint, including MX scales.
        self.early = alloc({k: EXT[k] for k in ("emb", "emb_sf", "eproj")}, d)
        self.ext["mapping"].copy_(torch.arange(2048, dtype=S).expand(B, -1).contiguous())
        self.banks = {}
        for src in BANKS:
            names = ["long", "index", "pages", "length", "partition", "append", "rope"]
            if src in C2:
                names.append("ring")
            self.banks[src] = {k: self.t[k] if src == 2 else torch.empty_like(self.t[k]) for k in names}
        # Golden runs retain destinations by rebinding their native pointers.
        # No debug copy kernel or host callback in the forward pass.
        self.taps = {}
        if capture:
            self.taps = alloc(
                dict(
                    route_ids=(torch.int64, 40, B, 6),
                    route_weights=(F, 40, B, 6),
                    wo=(BF, 40, B, 5120),
                    moe=(BF, 40, B, 5120),
                    residual=(BF, 40, B, 4, 5120),
                    topk2=(I32, 8, B, 512),
                    mapped=(I32, 8, B, 512),
                    used=(I32, 8, B),
                ),
                d,
            )
        self.swa = [torch.empty(B, 128 * 528, dtype=U, device=d) for _ in range(40)]
        self.stats = torch.empty(40, 48, dtype=I32, device=d)
        self.moe = torch.empty(B, 5120, dtype=BF, device=d)
        # vLLM may construct the runner under a BF16 default. Gate partials
        # and HC pre/post/comb are addressed as float* in the device ABI.
        self.gate_tmp = torch.empty(B, 384, dtype=F, device=d)

        def scratch():
            return list(
                alloc(
                    dict(
                        h=(BF, B, 4, 5120),
                        pre=(F, B, 4),
                        post=(F, B, 4),
                        comb=(F, B, 4, 4),
                        y=(BF, B, 5120),
                        work=(U, 53248),
                    ),
                    d,
                ).values()
            )

        self.ffn, self.att = scratch(), scratch()
        self.init = [
            torch.empty(B, 4, 5120, dtype=BF, device=d),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=F).repeat(B, 1).to(d),
            torch.zeros(B, 4, dtype=F, device=d),
            torch.eye(4, dtype=F).repeat(B, 1, 1).to(d),
            torch.zeros(B, 5120, dtype=BF, device=d),
        ]
        self.warm = dict(
            used=torch.zeros(B, dtype=I32, device=d), mapped=torch.full((B, 512), -1, dtype=I32, device=d)
        )
        self.mirror = torch.empty(40, 56, dtype=torch.int64, device=d)
        self.records = torch.empty(40 * lib.mega_record_bytes(), dtype=U, device=d)

    def metadata(self, pos, pages, rope):
        check(pos, (I32, B), "position")
        if (pos < 0).any() or (pos >= self.pages * 64).any():
            raise ValueError("position outside KV capacity")
        idx = torch.arange(B, dtype=I32)
        if pages is not None:
            self.t["owners"].copy_(idx)
            self.base.z["pos"].copy_(idx)
            for src, t in self.banks.items():
                ids = check(pages[src], (I32, B, self.pages), "pages")
                if ids.min() < 0 or ids.max() >= ids.numel() or ids.unique().numel() != ids.numel():
                    raise ValueError("shared or invalid page map")
                t["pages"].copy_(ids)
        self.t["swa_idx"][0].copy_(idx * 128 + pos % 128)
        slot = torch.arange(128, dtype=I32)
        self.base.z["sw_ids"][0].copy_(torch.where(slot <= pos[:, None], idx[:, None] * 128 + slot, -1))
        lengths = (pos + 1).tolist()
        key = (self.paired, tuple(min(32, (n + 511) // 512) for n in lengths))
        if self._split_key != key:
            splits = sparse_metadata(lengths, paired=self.paired)
            self.ext["splits"][: splits.numel()].copy_(splits)
            self._split_key = key
        for sources, n, append in ((C2, (pos + 1) // 2, pos % 2), ((20,), pos + 1, torch.ones_like(pos))):
            partition = score_partition(n)
            for src in sources:
                t = self.banks[src]
                t["length"].copy_(n)
                t["append"].copy_(append)
                t["partition"].copy_(partition)
                t["rope"].copy_(check(rope[src], (F, B, 64), "source RoPE", self.device))

    def _inputs(self, embedding, token, history, mask, position, pages, rope, rotation):
        d = self.device
        self.metadata(position, pages, rope)
        if len(rotation) != 40:
            raise ValueError("expected 40 rotation slices")
        torch.stack([check(r, (F, B, 64), "rotation", d) for r in rotation], out=self.rotations)
        self.init[0].copy_(check(embedding, (BF, B, 5120), "embedding", d)[:, None, :].expand(-1, 4, -1))
        for k, x in dict(token=token, mask=mask).items():
            self.ext[k].copy_(check(x, EXT[k], k))
        if pages is not None:
            self.ext["history"].copy_(check(history, EXT["history"], "history"))
        self._position = position.clone()
        self._next_history = torch.cat([token[:, None], history[:, :2]], 1)
        self.stats.zero_()
        self.ext["error"].fill_(-1)
        self.ext["result"].fill_(float("nan"))
        for value in self.taps.values():
            value.fill_(float("nan") if value.is_floating_point() else -2)

    def prepare(
        self,
        *,
        embedding,
        token,
        history,
        mask,
        position,
        pages,
        rope,
        rotation,
        layers,
        roots,
        final_weight,
    ):
        if self._pending:
            raise RuntimeError("finish the previous step before rebinding")
        if pages is None:
            raise ValueError("prepare requires page maps")
        self.ready = self._can_advance = False
        d = self.device
        if (
            len(layers) != 40
            or len(roots) not in (2, 40)
            or len({x.buffer.data_ptr() for x, _ in roots}) != len(roots)
        ):
            raise ValueError("expected 40 layers and 2 or 40 distinct registered roots")
        self.roots = roots
        for buf, delta in roots:
            check(delta, (torch.int64, 8), "peer deltas", d)
            if buf.buffer.device != d or not buf.buffer.is_contiguous() or not buf.buffer.nbytes:
                raise ValueError("bad POD buffer")
        self._inputs(embedding, token, history, mask, position, pages, rope, rotation)
        self.ext["final_weight"] = check(final_weight, (BF, 5120), "final norm", d)
        self._tables = {}
        self.windows = {}
        self.refs = []
        for layer, w in enumerate(layers):
            t = {**self.t, **self.banks[bank(layer)], "swa": self.swa[layer], **self.ext}
            if layer < 2:
                t.update(self.warm)
            if layer == 14:
                t.update(self.early)
            z = self.base.z.copy()
            moe, ffn = self.moe, self.ffn
            if self.taps:
                z["out"] = self.taps["wo"][layer]
                moe = self.taps["moe"][layer]
                ffn = [self.taps["residual"][layer], *self.ffn[1:]]
                if layer >= 2:
                    epoch = max(i for i, src in enumerate(INDEXED) if src <= layer)
                    for key in ("topk2", "mapped", "used"):
                        t[key] = self.taps[key][epoch]
            z.update(c2_x=self.att[4], rotation=self.rotations[layer])
            for k in ATT:
                ref = z[k]
                shape = ref.shape[1:]
                n = 36864 if layer in INDEXED else 32768
                if k == "wb":
                    shape = (n, 1280)
                if k == "wb_sf":
                    shape = (20, n)
                z[k] = check(w[k], (ref.dtype, *shape), f"L{layer} {k}", d)
            if layer in INDEXED:
                n = 1056 if layer in C2 else 544 if layer == 20 else 32
                z["c2_weight"] = check(w["project"], (BF, n, 5120), "project", d)
            if layer in BANKS:
                for k in ("norm", "knorm", "wk"):
                    t[k] = check(w[k], (t[k].dtype, *t[k].shape), k, d)
            ew = self.init[4]
            if layer in ENGRAM:
                table = w["engram"]
                # Retain immutable admission parameters and stable destinations.
                frozen = {k: table[k].clone() for k in ("factors", "moduli", "origins")}
                frozen["fetch"] = table["fetch"]
                if "projection_sf" in table:
                    frozen["projection_sf"] = True
                if self.window:
                    self.windows[layer] = EngramWindow(frozen)
                    cache = self.windows[layer].load(token, history, mask, d)
                else:
                    cache = cached_rows(token, history, mask, frozen, d)
                t.update(cache)
                self._tables[layer] = (frozen, cache)
                t["qk"] = check(table["qk"], EXT["qk"], "qk", d)
                dtype = BF
                if "projection_sf" in table:
                    dtype = torch.float8_e4m3fn
                    t["proj_sf"] = check(table["projection_sf"], (S, 96, 25600), "Engram projection sf", d)
                ew = check(table["projection"], (dtype, 25600, 6144), "Engram projection", d)
            buf, delta = roots[layer % len(roots)]
            pod = [check(x, spec, "native POD weight", d) for x, spec in zip(w["pod"], POD, strict=True)]

            def weights(group, spec):
                return [check(group[k], shape, k, d) for k, shape in spec.items()]

            expert = [
                buf.buffer,
                delta,
                *pod,
                moe,
                self.stats[layer],
                *weights(w, EXPERT),
                self.gate_tmp,
                *weights(w["ffn"], HC),
                *ffn,
                *weights(w["attention"], HC),
                *self.att,
            ]
            self.refs.append([*t.values(), *z.values(), *expert, *self.init, ew, self.mirror[layer]])
            if self.taps:
                self.refs[-1].extend([self.taps["route_ids"][layer], self.taps["route_weights"][layer]])
        self.rows = torch.tensor([[x.data_ptr() for x in seq] for seq in self.refs], dtype=torch.int64)
        self.mirror[:, :54].copy_(self.rows[:, :54].contiguous())
        record = torch.empty_like(self.records, device="cpu")
        rc = self.lib.mega_pack40(
            self.rows.data_ptr(),
            self.rows.shape[1],
            self.rank,
            self.pages,
            self.stride,
            record.data_ptr(),
            record.nbytes,
        )
        if rc:
            raise ValueError(f"record pack failed {rc}")
        self.records.copy_(record)
        self.ready = True

    def launch(self):
        if not self.ready or self.base.on_cpu:
            raise RuntimeError("prepare a fresh NPU step first")
        self.ready = False
        stream = torch.npu.current_stream(self.device).npu_stream
        self._stream = stream
        partial = self.base.partial
        rc = self.lib.mega_backbone40(
            self.records.data_ptr(), self.records.nbytes, partial.data_ptr(), partial.nbytes, stream
        )
        if rc:
            raise RuntimeError(f"mega_backbone40 failed {rc}")
        self._pending = True
        return self.ext["result"]

    def finish(self):
        """Check the device history and misses on the launch stream before reuse.

        This is a synchronous, rank-local admission guard. The caller must
        obtain EP group agreement before issuing any subsequent collective.
        """
        if not self._pending:
            raise RuntimeError("no launch to finish")
        if not self.base.on_cpu and torch.npu.current_stream(self.device).npu_stream != self._stream:
            raise RuntimeError("finish on the launch stream")
        errors = self.ext["error"].cpu()
        history = self.ext["history"].cpu()
        self._pending = False
        self._can_advance = False
        if errors.any() or not torch.equal(history, self._next_history):
            raise RuntimeError("Engram miss or invalid history, restore KV before preparing again")
        self._can_advance = True

    def advance(self, *, embedding, token, mask, rope, rotation):
        """Same 64 sessions, stream, page maps, roots and weights. Advance by one.

        No repack, address transfer, device cache reallocation or page scan.
        Host fetch is still required. A failed advance must be re-prepared.
        """
        if self.ready or self._pending or not self._can_advance:
            raise RuntimeError("advance requires a successfully finished step")
        if not self.base.on_cpu and torch.npu.current_stream(self.device).npu_stream != self._stream:
            raise RuntimeError("advance on the launch stream")
        self._can_advance = False
        history = self._next_history
        self._inputs(embedding, token, history, mask, self._position + 1, None, rope, rotation)
        for layer, (table, dst) in self._tables.items():
            if self.window:
                self.windows[layer].load(token, history, mask, self.device, dst)
                continue
            rows = cached_rows(token, history, mask, table, CPU)
            for k in ("tags", "codes", "scales"):
                dst[k].copy_(rows[k])
        self.ready = True
