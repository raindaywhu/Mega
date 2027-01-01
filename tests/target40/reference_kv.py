"""Independent PyTorch oracle. No access to candidate taps during reference construction."""

# upstream-test: deepgemm/tests/test_attention.py::ref_paged_mqa_logits
# upstream-test: flashmla/tests/quant.py::quantize_k_cache
import torch

from mega.quant import quantize_rows, unpack_rows
from mega.target40.kv import EPS, B


def rotate(x, coeff):
    tail = x[:, -64:].float().unflatten(-1, (32, 2))
    cos, sin = coeff.chunk(2, -1)
    z = torch.view_as_complex(tail.contiguous())
    result = torch.view_as_real(z * torch.complex(cos, sin)).flatten(1)
    return torch.cat((x[:, :-64], result.bfloat16()), 1)


def pack_key(x):
    groups = x.float().reshape(-1, 4, 32)
    exponents = torch.ceil(torch.log2(groups.abs().amax(2).clamp_min(6 * 2.0**-126) / 6))
    v = groups / torch.exp2(exponents.unsqueeze(-1))
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    distances = (v.abs().unsqueeze(-1) - grid).abs()
    code = distances.argmin(-1) + (v < 0).long() * 8
    code = code.reshape(-1, 128)
    return (code[:, ::2] + code[:, 1::2] * 16).byte(), (exponents + 127).byte()


def unpack_key(packed, scales):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    mag = grid[(codes & 7).long()] * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    return torch.where(codes >= 8, -mag, mag)


def sample(pair, seed):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=gen)

    d = {k: torch.zeros_like(x, device="cpu") for k, x in pair.data.items()}
    d["pages"].copy_(torch.randperm(B * pair.pages, generator=gen).view(B, -1))
    d["swa_idx"].copy_(torch.arange(2 * B).reshape(2, B) * 128 + torch.arange(B) * 13 % 128)
    d["length"].copy_(torch.tensor([1, 63, 64, 65, 127, 511, 512, 513, 578, 640] * 7)[:B])
    d["append"].fill_(1)
    d["append"][::9] = 0
    d["proj"].copy_(rand(B, 2, 512))
    d["ring"].copy_(rand(B, 32, 2, 512))
    d["proj"][:, 0, 448] = 3
    d["proj"][:, 1, 448] = 20
    d["norm"].fill_(1)
    d["knorm"].fill_(1)
    d["wk"][torch.arange(128), torch.arange(128) * 4] = 1
    d["wk"][8].zero_()
    d["wk"][8, 448] = 1
    d["wk"][64, 448] = 1
    phase = torch.arange(32) * torch.pi / 2
    d["rope"].copy_(torch.cat((phase.cos().round(), phase.sin().round())))
    d["rope"][:, 0] = 0
    d["rope"][:, 32] = 1
    d["window"].copy_(rand(2, B, 512))
    d["window"][0, :, 0] = -7
    d["window"][1, :, 0] = 9
    d["long"].fill_(0xCD)
    d["index"].fill_(0xCD)
    d["swa"].fill_(0xCD)
    pages = d["pages"].flatten().long()
    total = pair.pages * 64
    j = torch.arange(total)
    # Strictly increasing, BF16-exact old scores. New key head 8 can
    # either outrank all of them or be suppressed entirely by ReLU.
    codes = torch.zeros(total, 128, dtype=torch.uint8)
    codes[:, 0] = 2
    codes[:, 1:8] = 2 * ((j[:, None] >> torch.arange(6, -1, -1)) & 1).byte()
    x = codes[:, ::2] + 16 * codes[:, 1::2]
    d["index"][pages, :4096] = x.reshape(pair.pages, -1).repeat(B, 1)
    sf = (127 + j // 128).byte().repeat_interleave(4).view(pair.pages, -1)
    d["index"][pages, 4096:4352] = sf.repeat(B, 1)
    # Use different long values in each physical page, with poisoned padding.
    hist = d["long"][:, : 64 * 288].view(-1, 64, 288)
    hist[:, :, :256] = torch.randint(1, 127, (len(hist), 64, 1), generator=gen, dtype=torch.uint8)
    hist[:, :, 256:] = 56
    d["qsf"].fill_(0x7F7F)
    for h in range(9):
        d["q"][:, h, h // 2] = 2 << (4 * (h % 2))
        d["weight"][:, h] = 2 ** (7 - h) if h < 8 else 16384
    return d


def reference(d):
    n = d["length"].long()
    b = torch.arange(B)
    slot = (2 * n - d["append"]) % 32
    active = d["append"].bool()
    prev = d["ring"][b, (slot - 1) % 32]
    pair = torch.stack([prev, d["proj"]], 1)
    pooled = (pair[:, :, 0] * pair[:, :, 1].softmax(1)).sum(1).bfloat16()

    def rms(x, w):
        return torch.nn.functional.rms_norm(x.float(), (len(w),), w.float(), eps=EPS).bfloat16()

    latent = rms(pooled, d["norm"])
    key = rms((latent.float() @ d["wk"].float().T).bfloat16(), d["knorm"])
    kd, sf = pack_key(rotate(key, d["rope"]))
    compressed = quantize_rows(rotate(latent, d["rope"]), 288)
    pages = d["pages"].long()
    physical = pages[b, (n - 1).clamp_min(0) // 64]
    row = (n - 1) % 64
    index = d["index"].clone()
    raw = index[:, :4096].view(-1, 64, 64)
    scale = index[:, 4096:4352].view(-1, 64, 4)
    raw[physical[active], row[active]] = kd[active]
    scale[physical[active], row[active]] = sf[active]
    long = d["long"].clone()
    payload = long[:, : 64 * 288].view(-1, 64, 288)
    payload[physical[active], row[active]] = compressed[active]
    keys = unpack_key(raw[pages].flatten(1, 2), scale[pages].flatten(1, 2))
    q = unpack_key(d["q"], d["qsf"].permute(1, 2, 0).contiguous().view(torch.uint8))
    scores = (
        (torch.bmm(q, keys.transpose(1, 2)).relu() * d["weight"].float().unsqueeze(-1)).sum(1).bfloat16()
    )
    scores.masked_fill_(torch.arange(scores.size(1))[None, :] >= n[:, None], -torch.inf)
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :512]
    valid = torch.arange(512)[None, :] < n[:, None]
    mapped = pages.gather(1, ids // 64) * 64 + ids % 64
    kv = unpack_rows(payload[mapped[:, 0] // 64, mapped[:, 0] % 64]).masked_fill((n == 0)[:, None], 0)
    ids = ids.masked_fill(~valid, -1).int()
    windows = quantize_rows(d["window"].flatten(0, 1), 528)
    win = unpack_rows(windows).view(2, B, 512)
    swa = d["swa"].clone()
    swa[:, : 128 * 528].view(-1, 128, 528)[torch.arange(128), d["swa_idx"].flatten() % 128] = windows
    ring = d["ring"].clone()
    ring[b, slot] = d["proj"]
    return dict(
        cmp_len=n,
        kv2=kv,
        kv3_read=kv.clone(),
        topk2=ids,
        topk3_read=ids.clone(),
        window2=win[0],
        window3=win[1],
    ), dict(
        index=index,
        long=long,
        swa=swa,
        ring=ring,
        mapped=mapped.masked_fill(~valid, -1).int(),
        used=n.clamp_max(512).int(),
    )


def poison(pair):
    for k in ("topk2", "mapped", "topk3_read", "used"):
        pair.data[k].fill_(-99)
    for k in ("kv2", "kv3_read", "window2", "window3", "logits"):
        pair.data[k].fill_(float("nan"))
