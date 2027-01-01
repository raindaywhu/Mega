"""CPU reference for native MXFP4/MXFP8 paged rows.

Rows are little-endian packed caches: width 320 is 256 B of low-then-high
E2M1 nibbles plus 32 BF16 group-16 scales; width 544 is 512 B of E4M3FN plus
16 BF16 group-32 scales. FlashMLA uses 528 B (FP8 + 16 UE8M0) and
288 B (packed FP4 + 32 E4M3FN scales). ``unpack_rows`` is the normative replay decoder;
``quantize_rows`` is its deterministic test encoder.
"""

import torch

DIM = 512
FORMATS = {320: (256, 16), 544: (512, 32), 288: (256, 16), 528: (512, 32)}
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def unpack_rows(payload):
    """CPU, little-endian MXFP4 E2M1 G16 or E4M3FN G32 with format-specific scales."""
    if payload.device.type != "cpu" or payload.dtype != torch.uint8 or payload.ndim != 2:
        raise ValueError("need a CPU uint8 row matrix")
    width = payload.shape[1]
    if width in (320, 288):
        packed = payload[:, :256]
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        lut = torch.tensor(_E2M1)
        values = lut[(codes & 7).long()].masked_fill(codes == 8, 0.0)
        values = torch.where(codes >= 8, -values, values)
        size, group = FORMATS[320]
    elif width in (544, 528):
        values = payload[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        size, group = FORMATS[544]
    else:
        raise ValueError("unsupported payload width")
    raw = payload[:, size:].contiguous()
    if width == 528:
        if (raw == 255).any():
            raise ValueError("invalid UE8M0 scale")
        scale = torch.exp2(raw.float() - 127)
    elif width == 288:
        scale = raw.view(torch.float8_e4m3fn).float()
    else:
        scale = raw.view(torch.bfloat16).float()
    decoded = (values * scale.repeat_interleave(group, dim=1)).bfloat16()
    if not torch.isfinite(decoded).all() or (scale < 0).any():
        raise ValueError("invalid payload or scale")
    return decoded


def _power_of_two_scale(absmax, limit):
    # Smallest power of two that keeps the normalized block in range.
    ratio = (absmax / limit).clamp_min(2.0**-126)
    return torch.pow(2.0, torch.ceil(torch.log2(ratio)))


def quantize_rows(values, width):
    """Encode BF16 [rows, 512] rows into a packed CPU payload of ``width``."""
    if (
        values.device.type != "cpu"
        or values.dtype != torch.bfloat16
        or values.ndim != 2
        or values.shape[1] != DIM
        or width not in FORMATS
    ):
        raise ValueError("expected CPU BF16 [rows, 512] and width 288, 320, 528 or 544")
    rows = values.shape[0]
    f = values.float()
    if not torch.isfinite(f).all():
        raise ValueError("nonfinite values")
    if width in (544, 528):
        grouped = f.view(rows, 16, 32)
        peak = grouped.abs().amax(-1)
        scale = _power_of_two_scale(peak, 448.0)
        if width == 528:
            scale = torch.exp2((peak / 448).clamp_min(1e-4).log2().ceil())
        norm = (f.view(rows, 16, 32) / scale[..., None]).reshape(rows, DIM)
        data = norm.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
        group = 32
    else:
        grouped = f.view(rows, 32, 16)
        scale = _power_of_two_scale(grouped.abs().amax(-1), 6.0)
        if width == 288:
            scale = (grouped.abs().amax(-1) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
        norm = (grouped / scale[..., None]).reshape(rows, DIM)
        grid = torch.tensor(_E2M1)
        negative = norm < 0
        code = (norm.abs()[..., None] - grid).abs().argmin(-1).to(torch.uint8)
        code = code | (negative.to(torch.uint8) << 3)
        if width == 288:
            # E2M1 round-to-nearest-even, preserving negative zero.
            edges = (grid[:-1] + grid[1:]) / 2
            mag = norm.abs()
            lower = torch.bucketize(mag, edges)
            tie = mag == edges[lower.clamp_max(6)]
            code = (lower + (tie & ((lower & 1) != 0))).byte()
            code |= torch.signbit(norm).byte() << 3
        else:
            code = code.masked_fill(code == 8, 0)
        code = code.view(rows, 256, 2)
        data = (code[..., 0] | (code[..., 1] << 4)).contiguous()
        group = 16
    if width in (528, 288):
        raw = (
            (scale.log2() + 127).byte() if width == 528 else scale.to(torch.float8_e4m3fn).view(torch.uint8)
        )
        return torch.cat((data, raw), dim=1).contiguous()
    scale_bytes = scale.to(torch.bfloat16).contiguous().view(torch.uint16).view(torch.uint8)
    scale_bytes = scale_bytes.view(rows, DIM // group, 2).reshape(rows, DIM // group * 2)
    return torch.cat((data, scale_bytes), dim=1).contiguous()


def dequant_pages(cache, width):
    """Decode a packed CPU page pool [pages, page, 1, width] to BF16 rows."""
    if cache.ndim != 4 or cache.shape[2:] != (1, width) or cache.dtype != torch.uint8:
        raise ValueError("expected packed CPU [pages, page, 1, width] cache")
    flat = cache.reshape(-1, width)
    return unpack_rows(flat).view(*cache.shape[:2], 1, DIM)


def materialize_packed(compressed, swa, slots):
    """Gather packed page rows into packed BF16 tiles (reference only)."""
    ids = slots.long()

    def read(cache, index):
        width = cache.shape[-1]
        flat = cache.reshape(-1, width)
        valid = (index >= 0) & (index < flat.shape[0])
        raw = flat.index_select(0, index.clamp(0, flat.shape[0] - 1).reshape(-1))
        values = unpack_rows(raw).view(*index.shape, DIM)
        rows = values.float().masked_fill(~valid[..., None], 0.0).bfloat16()
        return rows, valid

    values, mask = read(compressed, ids)
    values[:, 128:256], mask[:, 128:256] = read(swa, ids[:, 128:256])
    kv = values.new_zeros(values.shape)
    keep = mask.unsqueeze(-1)
    kv[:] = torch.where(keep, values, 0.0)
    return kv, mask
