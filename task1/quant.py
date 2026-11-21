"""D5 quantizer shared by Q1, Q2 and Q3: asymmetric, groups of 128 input columns per row, FP16 scale,
b-bit zero-point, round half-to-even, no clipping. Packing is little-endian bit packing per tensor."""
import math, torch

G = 128


def quantize(W, b, g=G):
    """Return (codes uint8 [d_out, d_in], scale fp16 [d_out, d_in/g], zero uint8 [d_out, d_in/g])."""
    d_out, d_in = W.shape
    assert d_in % g == 0, "pad columns to a multiple of the group size"   # never triggered for Qwen2.5-1.5B
    w = W.float().reshape(d_out, d_in // g, g)
    lo, hi = w.amin(-1), w.amax(-1)
    qmax = 2 ** b - 1
    s = ((hi - lo) / qmax).half().float()        # scale is stored in FP16, so compute with the stored value
    s = torch.where(s > 0, s, torch.ones_like(s))  # constant group: any scale reproduces it exactly
    z = torch.clamp(torch.round(-lo / s), 0, qmax)
    q = torch.clamp(torch.round(w / s[..., None]) + z[..., None], 0, qmax)
    return q.to(torch.uint8).reshape(d_out, d_in), s.half(), z.to(torch.uint8)


def dequant(q, s, z, g=G):
    d_out, d_in = q.shape
    w = (q.reshape(d_out, d_in // g, g).float() - z[..., None].float()) * s[..., None].float()
    return w.reshape(d_out, d_in).half()


def fake_quant(W, b, g=G):
    return dequant(*quantize(W, b, g), g)


def _pack_bits(codes, b):
    """Pack uint8 codes (< 2**b) into a little-endian bit stream, padded to a whole byte."""
    c = codes.reshape(-1).to(torch.int32)
    bits = ((c[:, None] >> torch.arange(b, device=c.device)) & 1).reshape(-1).to(torch.uint8)
    pad = (-bits.numel()) % 8
    bits = torch.cat([bits, bits.new_zeros(pad)]).reshape(-1, 8)
    return (bits.to(torch.int32) << torch.arange(8, device=bits.device)).sum(1).to(torch.uint8)


def _unpack_bits(stream, b, n):
    bits = ((stream.to(torch.int32)[:, None] >> torch.arange(8, device=stream.device)) & 1).reshape(-1)[: n * b]
    return (bits.reshape(n, b) << torch.arange(b, device=stream.device)).sum(1).to(torch.uint8)


def pack(q, s, z, b):
    """Serialized bytes: codes, then FP16 scales, then b-bit zero-points (row-major)."""
    return {"codes": _pack_bits(q, b), "scales": s.contiguous().view(torch.uint8).reshape(-1), "zeros": _pack_bits(z, b)}


def unpack(packed, b, shape, g=G):
    d_out, d_in = shape
    q = _unpack_bits(packed["codes"], b, d_out * d_in).reshape(d_out, d_in)
    s = packed["scales"].view(torch.float16).reshape(d_out, d_in // g)
    z = _unpack_bits(packed["zeros"], b, d_out * d_in // g).reshape(d_out, d_in // g)
    return q, s, z


def packed_bytes(shape, b, g=G):
    """Exact serialized size of one tensor (matches len of pack() output; tested)."""
    d_out, d_in = shape
    groups = d_out * d_in // g
    return math.ceil(d_out * d_in * b / 8) + 2 * groups + math.ceil(groups * b / 8)
