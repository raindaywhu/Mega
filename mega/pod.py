"""POD native routed MXFP4 and shared FP8 contracts for V4.1-Flash."""

import torch

from .v41 import pack_mhc_activation


def pack_expert_a4(y):
    """CPU MHC epilogue for finite BF16, scaleAlg=2, dstTypeMax 7.25.

    This is distinct from paged KV quantization and from rounding FP32 SwiGLU.
    """
    if y.device.type != "cpu" or y.dtype != torch.bfloat16 or y.ndim != 2 or y.size(1) % 128:
        raise ValueError("expected BF16 CPU [rows, H] with 128-aligned H")
    if not torch.isfinite(y).all():
        raise ValueError("nonfinite HC input")
    groups = y.reshape(y.size(0), y.size(1) // 32, 32)
    peak = groups.float().abs().amax(-1)
    ratio = peak * (1.0 / 7.25)
    mantissa, power = torch.frexp(ratio)
    # Subnormal ratios use exponent byte zero. The reciprocal is also
    # flushed to zero if it would be subnormal.
    sf = torch.where(ratio < torch.finfo(torch.float32).tiny, 0, power + 127 - (mantissa == 0.5).int())
    inv = torch.ldexp(torch.ones_like(peak), 127 - sf)
    inv = inv.masked_fill((peak == 0) | (sf >= 254), 0)
    scaled = groups * inv.bfloat16().unsqueeze(2)
    mag = scaled.abs().float().flatten(1)
    cuts = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    nib = torch.bucketize(mag, cuts)
    odd_tie = nib.remainder(2).bool() & (cuts[nib.clamp_max(6)] == mag)
    code = (nib + odd_tie + (scaled.flatten(1) < 0).int() * 8).byte()
    return (code[:, ::2] | (code[:, 1::2] << 4)).view(torch.int8), sf.byte().contiguous().view(torch.int16)


def expert_inputs(y):
    """Produce the four row-major views consumed alongside the BF16 router."""
    f4, s4 = pack_expert_a4(y)
    f8, s8 = pack_mhc_activation(y, "row")
    return dict(y_fp8=f8, y_fp8_routed_sf=s8, y_fp4=f4, y_routed_sf=s4)


def native_weights(l1, l2, *, shared=False):
    """Prepare original gate||up and down matrices for the native POD stages.

    Routed [E,N,K/2] packed int8, shared [N,K] E4M3FN. SF tensors store
    two UE8M0 bytes per int16 along K. No dequantization or exponent shift.
    """
    dtype = torch.float8_e4m3fn if shared else torch.int8
    width = 1 if shared else 2
    gate, down = l1[0], l2[0]
    if (
        gate.ndim != (2 if shared else 3)
        or down.ndim != gate.ndim
        or gate.shape[:-2] != down.shape[:-2]
        or gate.shape[-2] != 2 * down.shape[-1] * width
        or down.shape[-2] != gate.shape[-1] * width
    ):
        raise ValueError("expected matching raw gate||up and down matrices")

    def blocks(t, first):
        # Gate and up each supply 128 rows of a 256-row N block.
        if first:
            t = t.unflatten(-2, (2, -1, 128)).transpose(-4, -3).flatten(-3, -2)
        else:
            t = t.unflatten(-2, (-1, 256))
        return t

    def prepare(pair, first):
        w, sf = pair
        if (
            w.dtype != dtype
            or w.size(-2) % 256
            or w.size(-1) % 32
            or w.size(-1) * width % 64
            or sf.dtype != torch.int16
            or sf.device != w.device
            or sf.shape != (*w.shape[:-1], w.size(-1) * width // 64)
        ):
            raise ValueError("unexpected POD weight or scale layout")
        b = blocks(w.contiguous().view(torch.uint8), first)
        # Native MMA packs K64 FP4 (or K32 FP8) into the same 32-byte lane.
        nz = b.unflatten(-1, (-1, 32)).transpose(-3, -2).contiguous()
        return nz.reshape(b.shape).view(dtype), blocks(sf, first).transpose(-1, -2).contiguous()

    return prepare(l1, True), prepare(l2, False)
