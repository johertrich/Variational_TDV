"""Triton convolutions for TDV in channels_last memory, shape-agnostic (no tuning per image size): one implicit-GEMM
kernel for k x k convolutions with stride s and zero padding p (NCHW tensors in channels_last layout, no bias), forward
or transposed, with fused elementwise epilogues, and a 5x5 binomial blur. A transposed convolution is computed as the
sub-pixel convolution over the input cells whose s^2 output phases are extra output columns (see prepare), so no tap
is ever masked. The epilogues are applied to the output tile c (times the per-sample output-channel scale scale_out of
shape (B or 1, C_out), if given) before it is stored:

  "none"      out = c
  "residual"  out = aux + c [times aux2]                      (out may alias aux)
  "swish"     out = swish(c) [times vec], out2 = swish'(c), out3 = swish''(c)
  "gain"      out = (aux * c [+ src]) [times vec], out2 = c, out3 = aux2 * c
  "head"      z = aux + c, out = tanh(z) * vec, out2 = sech^2(z) * vec, energy[b] = sum(log cosh(z) * vec)

Weights are prepared once by prepare(). Tiles are fixed per channel count; with autotune = True the forward kernel's
are tuned per channel count (never per image size). The dots run in fp32 ("ieee") whatever the process-wide
fp32_precision flag says, as cuDNN does for NCHW convolutions under "tf32": with true TF32 convolutions
(input_precision="tf32", or the experimental module default tf32 = True; operands rounded to nearest as cuDNN does
in channels_last) the gradient of the TDV is off by ~3e-3 and PANOC-lite
no longer reaches its 1e-3 tolerance (measured 2026-11-09). The energy is reduced with atomics (summation order not
fixed), everything else is deterministic.

An explicit input_precision is local to the convolution and its backward. HVP setup uses IEEE FP32; an approximate
HVP application must request TF32 explicitly, so detached power iteration can opt in without changing solver precision.

Very narrow FP32 3x3 stride-1 convolutions use direct FMA kernels instead of padding a matrix tile to 16 channels.
The narrow-input kernel accepts image strides directly. Scalar-channel weight gradients use a vector reduction.
Channel counts are compile-time constants; image dimensions remain runtime values in every kernel.

Autograd: when grad mode is on and an input requires grad, conv and blur run as autograd functions whose backward is
Triton as well: one elementwise kernel differentiates the epilogue (gradients of the GEMM output and of aux, aux2,
src, vec and scale_out, the per-channel ones as deterministic partial sums), the input gradient is the convolution in
the opposite direction (the prepared weight of that direction is passed as partner) and the weight gradient a split-K
GEMM over the pixels with deterministic partial sums. Strided forward IEEE weight gradients process consecutive
chunks for cache reuse. Plain residual additions reuse the incoming gradient; unscaled residual and head gradients
share a buffer where their derivatives agree. The forward then stores the raw GEMM tile only when the
epilogue's backward needs it, and never accumulates in place. Without grad nothing changes.
"""
import itertools
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["prepare", "conv", "blur"]

autotune = False
tf32 = False
configs = [
    triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k}, num_warps=w, num_stages=s)
    for m, n, k, w, s in [
        (128, 32, 32, 4, 3), (64, 32, 32, 4, 3), (256, 32, 32, 8, 3), (128, 64, 32, 4, 3), (64, 64, 32, 4, 3),
        (64, 64, 32, 4, 4), (128, 128, 32, 8, 3), (64, 128, 32, 4, 3), (128, 32, 16, 4, 3), (64, 64, 16, 4, 3),
        (128, 64, 16, 4, 3), (32, 32, 16, 2, 3),
    ]
]
channels_last = torch.channels_last


@triton.jit
def _round_tf32(x):
    """x rounded to the nearest TF32 value (10-bit mantissa), as cuBLAS and cuDNN round the operands of a TF32
    product; the tensor cores themselves truncate, which biases every product the same way."""
    return ((x.to(tl.int32, bitcast=True) + 0x1000) & -8192).to(tl.float32, bitcast=True)


@triton.jit
def _gather(my, mx, m_ok, ty, tx, offset, H_in, W_in, STRIDE: tl.constexpr, TRANSPOSED: tl.constexpr):
    """Input pixel of row (my, mx) for tap (ty, tx) and its validity."""
    if TRANSPOSED:
        iy = my + offset - ty
        ix = mx + offset - tx
    else:
        iy = my * STRIDE + offset + ty
        ix = mx * STRIDE + offset + tx
    ok = m_ok & (iy >= 0) & (iy < H_in) & (ix >= 0) & (ix < W_in)
    return iy, ix, ok


@triton.jit
def _epilogue(acc, out_offset, mask, b, co, co_ok, sout_ptr, aux_ptr, aux2_ptr, src_ptr, vec_ptr, out_ptr, out2_ptr,
              out3_ptr, energy_ptr, acc_ptr, sout_bs, vec_bs, SCALE_OUT: tl.constexpr, EPILOGUE: tl.constexpr,
              HAS_SRC: tl.constexpr, HAS_AUX2: tl.constexpr, HAS_VEC: tl.constexpr, STORE2: tl.constexpr,
              STORE3: tl.constexpr, ENERGY: tl.constexpr, STORE_ACC: tl.constexpr):
    if STORE_ACC:
        tl.store(acc_ptr + out_offset, acc, mask=mask)
    if SCALE_OUT:
        acc = acc * tl.load(sout_ptr + b * sout_bs + co, mask=co_ok, other=0.0)[None, :]
    if EPILOGUE == 1:
        acc += tl.load(aux_ptr + out_offset, mask=mask, other=0.0)
        if HAS_AUX2:
            acc *= tl.load(aux2_ptr + out_offset, mask=mask, other=0.0)
        tl.store(out_ptr + out_offset, acc, mask=mask)
    elif EPILOGUE == 2:
        sp = tl.sigmoid(acc)
        sm = tl.sigmoid(-acc)
        sig_p = sp * sm
        y = acc * sp
        if HAS_VEC:
            y *= tl.load(vec_ptr + b * vec_bs + co, mask=co_ok, other=0.0)[None, :]
        tl.store(out_ptr + out_offset, y, mask=mask)
        if STORE2:
            tl.store(out2_ptr + out_offset, sp + acc * sig_p, mask=mask)
        if STORE3:
            tl.store(out3_ptr + out_offset, sig_p * (2.0 + acc * (sm - sp)), mask=mask)
    elif EPILOGUE == 3:
        t = acc * tl.load(aux_ptr + out_offset, mask=mask, other=0.0)
        if HAS_SRC:
            t += tl.load(src_ptr + out_offset, mask=mask, other=0.0)
        if HAS_VEC:
            t *= tl.load(vec_ptr + b * vec_bs + co, mask=co_ok, other=0.0)[None, :]
        tl.store(out_ptr + out_offset, t, mask=mask)
        if STORE2:
            tl.store(out2_ptr + out_offset, acc, mask=mask)
        if STORE3:
            tl.store(out3_ptr + out_offset, acc * tl.load(aux2_ptr + out_offset, mask=mask, other=0.0), mask=mask)
    elif EPILOGUE == 4:
        z = acc + tl.load(aux_ptr + out_offset, mask=mask, other=0.0)
        v = tl.load(vec_ptr + b * vec_bs + co, mask=co_ok, other=0.0)[None, :]
        sp = tl.sigmoid(2.0 * z)
        sm = tl.sigmoid(-2.0 * z)
        tl.store(out_ptr + out_offset, (sp - sm) * v, mask=mask)
        if STORE2:
            tl.store(out2_ptr + out_offset, 4.0 * sp * sm * v, mask=mask)
        if ENERGY:
            az = tl.abs(z)
            e = (az + libdevice.log1p(tl.exp(-2.0 * az)) - 0.69314718056) * v
            tl.atomic_add(energy_ptr + b, tl.sum(tl.where(mask, e, 0.0)))
    else:
        tl.store(out_ptr + out_offset, acc, mask=mask)


@triton.jit
def _small_input_kernel(
    X, W, S, A, A2, SRC, V, Y, Y2, Y3, E, RAW, CI: tl.constexpr, N: tl.constexpr,
    HI, WI, HO, WO, OFFSET, SB, VB, XB, XC, XH, XW,
    TRANSPOSED: tl.constexpr, SCALE: tl.constexpr, EP: tl.constexpr, HAS_SRC: tl.constexpr, HAS_A2: tl.constexpr,
    HAS_V: tl.constexpr, ST2: tl.constexpr, ST3: tl.constexpr, ENERGY: tl.constexpr, STORE_RAW: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Direct outer products for a narrow input; preserve tap/channel FMA order and read arbitrary image strides."""
    b = tl.program_id(2)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    my, mx = m // WO, m % WO
    acc = tl.full((BM, BN), 0., tl.float32)
    for tap in tl.static_range(9):
        iy, ix, valid = _gather(my, mx, m < HO * WO, tap // 3, tap % 3, OFFSET, HI, WI, 1, TRANSPOSED)
        for ci in tl.static_range(CI):
            x = tl.load(X + b * XB + ci * XC + iy * XH + ix * XW, valid, other=0.)
            w = tl.load(W + (tap * CI + ci) * N + n, n < N, other=0.)
            acc = tl.fma(x[:, None], w[None, :], acc)
    off = ((b * HO + my) * WO + mx)[:, None] * N + n[None, :]
    mask = (m < HO * WO)[:, None] & (n < N)[None, :]
    _epilogue(acc, off, mask, b, n, n < N, S, A, A2, SRC, V, Y, Y2, Y3, E, RAW, SB, VB,
              SCALE, EP, HAS_SRC, HAS_A2, HAS_V, ST2, ST3, ENERGY, STORE_RAW)


@triton.jit
def _small_output_kernel(
    X, W, S, A, A2, SRC, V, Y, Y2, Y3, E, RAW, CI: tl.constexpr, N: tl.constexpr,
    HI, WI, HO, WO, OFFSET, SB, VB,
    TRANSPOSED: tl.constexpr, SCALE: tl.constexpr, EP: tl.constexpr, HAS_SRC: tl.constexpr, HAS_A2: tl.constexpr,
    HAS_V: tl.constexpr, ST2: tl.constexpr, ST3: tl.constexpr, ENERGY: tl.constexpr, STORE_RAW: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    """Direct channel reduction for a narrow output; nearby programs share an input tile across output channels."""
    pid = tl.program_id(0)
    co = pid % N
    m = pid // N * BM + tl.arange(0, BM)
    b = tl.program_id(1)
    my, mx = m // WO, m % WO
    acc = tl.full((BM,), 0., tl.float32)
    for block in range(tl.cdiv(CI, BK)):
        ci = block * BK + tl.arange(0, BK)
        partial = tl.full((BM, BK), 0., tl.float32)
        for tap in tl.static_range(9):
            iy, ix, valid = _gather(my, mx, m < HO * WO, tap // 3, tap % 3, OFFSET, HI, WI, 1, TRANSPOSED)
            x = tl.load(X + (((b * HI + iy) * WI + ix) * CI)[:, None] + ci[None, :],
                        valid[:, None] & (ci < CI)[None, :], other=0.)
            w = tl.load(W + (tap * CI + ci) * N + co, ci < CI, other=0.)
            partial = tl.fma(x, w[None, :], partial)
        acc += tl.sum(partial, axis=1)
    n = co + tl.arange(0, 1)
    off = ((b * HO + my) * WO + mx)[:, None] * N + n[None, :]
    mask = tl.broadcast_to((m < HO * WO)[:, None], (BM, 1))
    _epilogue(acc[:, None], off, mask, b, n, n < N, S, A, A2, SRC, V, Y, Y2, Y3, E, RAW, SB, VB,
              SCALE, EP, HAS_SRC, HAS_A2, HAS_V, ST2, ST3, ENERGY, STORE_RAW)


@triton.jit
def _conv_kernel(
    x_ptr, w_ptr, sout_ptr, aux_ptr, aux2_ptr, src_ptr, vec_ptr, out_ptr, out2_ptr, out3_ptr, energy_ptr, acc_ptr,
    C_in: tl.constexpr, C_out: tl.constexpr, N: tl.constexpr,
    H_in, W_in, H_out, W_out, offset, sout_bs, vec_bs,
    TAPS: tl.constexpr, STRIDE: tl.constexpr, TRANSPOSED: tl.constexpr, ALIGN_IN: tl.constexpr,
    ALIGN_OUT: tl.constexpr, SCALE_OUT: tl.constexpr, EPILOGUE: tl.constexpr, HAS_SRC: tl.constexpr,
    HAS_AUX2: tl.constexpr, HAS_VEC: tl.constexpr, STORE2: tl.constexpr, STORE3: tl.constexpr, ENERGY: tl.constexpr,
    STORE_ACC: tl.constexpr, TF32: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Row m = output pixel (forward) or input cell (transposed), column n = output channel (forward) or phase and
    output channel (transposed): out[m, n] = sum_{t, ci} x[s m + offset + t, ci] w[t, ci, n] forward and
    out[s m + p, co] = sum_{t, ci} x[m + offset - t, ci] w[t, ci, p C_out + co] transposed, with offset = -padding or
    the cell offset c of prepare. The taps run over the pixel-flattened rows (no 2D tile: measured no gain); ALIGN_IN
    and ALIGN_OUT (gcd of the channel counts with 16) let the loads and stores vectorise along the channels."""
    b = tl.program_id(2)
    if TRANSPOSED:
        rows = tl.cdiv(H_out, STRIDE)
        cols = tl.cdiv(W_out, STRIDE)
    else:
        rows = H_out
        cols = W_out
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    my = m // cols
    mx = m % cols
    m_ok = m < rows * cols
    n_ok = tl.max_constancy(n < N, ALIGN_OUT)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    nk = tl.cdiv(C_in, BLOCK_K)
    for it in range(0, TAPS * TAPS * nk):
        tap = it // nk
        ci = (it - tap * nk) * BLOCK_K + tl.arange(0, BLOCK_K)
        ty = tap // TAPS
        tx = tap - ty * TAPS
        iy, ix, ok = _gather(my, mx, m_ok, ty, tx, offset, H_in, W_in, STRIDE, TRANSPOSED)
        ci_ok = tl.max_constancy(ci < C_in, ALIGN_IN)
        a_row = tl.multiple_of(((b * H_in + iy) * W_in + ix) * C_in, ALIGN_IN)
        w_row = tl.multiple_of((tap * C_in + ci) * N, ALIGN_OUT)
        a = tl.load(x_ptr + a_row[:, None] + ci[None, :], mask=ok[:, None] & ci_ok[None, :], other=0.0)
        w = tl.load(w_ptr + w_row[:, None] + n[None, :], mask=ci_ok[:, None] & n_ok[None, :], other=0.0)
        if TF32:
            acc = tl.dot(_round_tf32(a), _round_tf32(w), acc, input_precision="tf32")
        else:
            acc = tl.dot(a, w, acc, input_precision="ieee")
    if TRANSPOSED:
        co = n % C_out
        phase = n // C_out
        py = phase // STRIDE
        px = phase % STRIDE
        oy = my * STRIDE
        ox = mx * STRIDE
        col = (py * W_out + px) * C_out + co
        mask = m_ok[:, None] & n_ok[None, :] & (oy[:, None] + py[None, :] < H_out) & (ox[:, None] + px[None, :] < W_out)
    else:
        co = n
        oy = my
        ox = mx
        col = co
        mask = m_ok[:, None] & n_ok[None, :]
    out_row = tl.multiple_of(((b * H_out + oy) * W_out + ox) * C_out, ALIGN_OUT)
    out_offset = out_row[:, None] + col[None, :]
    _epilogue(acc, out_offset, mask, b, co, n_ok, sout_ptr, aux_ptr, aux2_ptr, src_ptr, vec_ptr, out_ptr, out2_ptr,
              out3_ptr, energy_ptr, acc_ptr, sout_bs, vec_bs, SCALE_OUT, EPILOGUE, HAS_SRC, HAS_AUX2, HAS_VEC, STORE2,
              STORE3, ENERGY, STORE_ACC)


_tuned = triton.autotune(
    configs=configs, key=["C_in", "N", "TAPS", "STRIDE", "TRANSPOSED", "EPILOGUE", "HAS_SRC", "HAS_AUX2", "HAS_VEC",
                          "STORE2", "STORE3", "ENERGY", "SCALE_OUT", "STORE_ACC"],
    reset_to_zero=["energy_ptr"], restore_value=["out_ptr"])(_conv_kernel)


@triton.jit
def _weight_grad_kernel(
    x_ptr, g_ptr, dw_ptr, C_in: tl.constexpr, C_out: tl.constexpr, N: tl.constexpr,
    H_in, W_in, H_out, W_out, offset, total, chunks, groups, ci_blocks, n_blocks,
    TAPS: tl.constexpr, STRIDE: tl.constexpr, TRANSPOSED: tl.constexpr, ALIGN_IN: tl.constexpr,
    ALIGN_OUT: tl.constexpr, TF32: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_CI: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """dw[group, t, ci, n] = sum over this group's chunks of BLOCK_P rows (batch and pixels flattened) of
    x[gather(m, t), ci] g[m, n], the rows and the gather as in _conv_kernel; one program per (group, tap, ci block,
    n block), the tap fastest so that the programs sharing rows run together."""
    pid = tl.program_id(0)
    tap = pid % (TAPS * TAPS)
    pid = pid // (TAPS * TAPS)
    cb = pid % ci_blocks
    pid = pid // ci_blocks
    nb = pid % n_blocks
    group = pid // n_blocks
    ty = tap // TAPS
    tx = tap - ty * TAPS
    ci = cb * BLOCK_CI + tl.arange(0, BLOCK_CI)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    ci_ok = tl.max_constancy(ci < C_in, ALIGN_IN)
    n_ok = tl.max_constancy(n < N, ALIGN_OUT)
    if TRANSPOSED:
        rows = tl.cdiv(H_out, STRIDE)
        cols = tl.cdiv(W_out, STRIDE)
        co = n % C_out
        phase = n // C_out
        py = phase // STRIDE
        px = phase % STRIDE
        col = (py * W_out + px) * C_out + co
    else:
        rows = H_out
        cols = W_out
        col = n
    cells = rows * cols
    acc = tl.zeros((BLOCK_CI, BLOCK_N), dtype=tl.float32)
    if STRIDE > 1 and not TRANSPOSED and not TF32:
        # Consecutive chunks reuse neighboring strided input tiles in the cache.
        begin = group * tl.cdiv(chunks, groups)
        end = tl.minimum(begin + tl.cdiv(chunks, groups), chunks)
        step = 1
    else:
        begin, end, step = group, chunks, groups
    for chunk in range(begin, end, step):
        r = chunk * BLOCK_P + tl.arange(0, BLOCK_P)
        b = r // cells
        m = r - b * cells
        my = m // cols
        mx = m % cols
        m_ok = r < total
        iy, ix, ok = _gather(my, mx, m_ok, ty, tx, offset, H_in, W_in, STRIDE, TRANSPOSED)
        if TRANSPOSED:
            oy = my * STRIDE
            ox = mx * STRIDE
            g_ok = m_ok[:, None] & n_ok[None, :] & (oy[:, None] + py[None, :] < H_out) & \
                (ox[:, None] + px[None, :] < W_out)
        else:
            oy = my
            ox = mx
            g_ok = m_ok[:, None] & n_ok[None, :]
        a_row = tl.multiple_of(((b * H_in + iy) * W_in + ix) * C_in, ALIGN_IN)
        g_row = tl.multiple_of(((b * H_out + oy) * W_out + ox) * C_out, ALIGN_OUT)
        a = tl.load(x_ptr + a_row[:, None] + ci[None, :], mask=ok[:, None] & ci_ok[None, :], other=0.0)
        g = tl.load(g_ptr + g_row[:, None] + col[None, :], mask=g_ok, other=0.0)
        if TF32:
            acc = tl.dot(tl.trans(_round_tf32(a)), _round_tf32(g), acc, input_precision="tf32")
        else:
            acc = tl.dot(tl.trans(a), g, acc, input_precision="ieee")
    dw_row = ((group * TAPS * TAPS + tap) * C_in + ci) * N
    tl.store(dw_ptr + dw_row[:, None] + n[None, :], acc, mask=ci_ok[:, None] & n_ok[None, :])


@triton.jit
def _vector_weight_grad_kernel(
    X, G, DW, CI: tl.constexpr, N: tl.constexpr, HI, WI, HO, WO, OFFSET, TOTAL, CHUNKS, GROUPS,
    TAPS: tl.constexpr, TRANSPOSED: tl.constexpr, SCALAR_INPUT: tl.constexpr,
    P: tl.constexpr, C: tl.constexpr, BLOCKS: tl.constexpr,
):
    """Weight gradient with one scalar channel: accumulate independent pixel lanes, then reduce deterministically."""
    pid = tl.program_id(0)
    tap = pid % (TAPS * TAPS)
    pid = pid // (TAPS * TAPS)
    large_block = pid % BLOCKS
    group = pid // BLOCKS
    big = large_block * C + tl.arange(0, C)
    big_size = N if SCALAR_INPUT else CI
    acc = tl.full((P, C), 0., tl.float32)
    for chunk in range(group, CHUNKS, GROUPS):
        r = chunk * P + tl.arange(0, P)
        b = r // (HO * WO)
        m = r % (HO * WO)
        my, mx = m // WO, m % WO
        iy, ix, valid = _gather(my, mx, r < TOTAL, tap // TAPS, tap % TAPS, OFFSET, HI, WI, 1, TRANSPOSED)
        if SCALAR_INPUT:
            x = tl.load(X + ((b * HI + iy) * WI + ix) * CI, valid, other=0.)
            g = tl.load(G + ((b * HO * WO + m) * N)[:, None] + big[None, :],
                        (r < TOTAL)[:, None] & (big < N)[None, :], other=0.)
            acc = tl.fma(x[:, None], g, acc)
        else:
            x = tl.load(X + (((b * HI + iy) * WI + ix) * CI)[:, None] + big[None, :],
                        valid[:, None] & (big < CI)[None, :], other=0.)
            g = tl.load(G + (b * HO * WO + m) * N, r < TOTAL, other=0.)
            acc = tl.fma(x, g[:, None], acc)
    value = tl.sum(acc, axis=0)
    offset = (group * TAPS * TAPS + tap) * CI * N + big
    tl.store(DW + offset, value, big < big_size)


@triton.jit
def _epilogue_backward_kernel(
    acc_ptr, dout_ptr, dout2_ptr, dout3_ptr, denergy_ptr, sout_ptr, aux_ptr, aux2_ptr, src_ptr, vec_ptr, dacc_ptr,
    daux_ptr, daux2_ptr, dsrc_ptr, dsout_ptr, dvec_ptr, B, C, HW, sout_bs, vec_bs,
    EPILOGUE: tl.constexpr, SCALE_OUT: tl.constexpr, HAS_SRC: tl.constexpr, HAS_AUX2: tl.constexpr,
    HAS_VEC: tl.constexpr, HAS_D2: tl.constexpr, HAS_D3: tl.constexpr, ENERGY: tl.constexpr, DAUX: tl.constexpr,
    DAUX2: tl.constexpr, DSRC: tl.constexpr, DSOUT: tl.constexpr, DVEC: tl.constexpr, ALIGN: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Gradients of the epilogue (module docstring) from those of out, out2, out3 and energy: dacc of the raw GEMM
    tile, daux, daux2, dsrc elementwise, and for scale_out and vec the sums over this program's pixels, stored per
    (pixel block, sample, channel)."""
    b = tl.program_id(2)
    pix = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = tl.max_constancy(c < C, ALIGN)
    row = tl.multiple_of((b * HW + pix) * C, ALIGN)
    off = row[:, None] + c[None, :]
    mask = (pix < HW)[:, None] & c_ok[None, :]
    acc = tl.load(acc_ptr + off, mask=mask, other=0.0)
    if SCALE_OUT:
        s = tl.load(sout_ptr + b * sout_bs + c, mask=c_ok, other=0.0)[None, :]
        cv = acc * s
    else:
        cv = acc
    dout = tl.load(dout_ptr + off, mask=mask, other=0.0)
    if HAS_VEC:
        v = tl.load(vec_ptr + b * vec_bs + c, mask=c_ok, other=0.0)[None, :]
    dv = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32)
    if EPILOGUE == 1:
        if HAS_AUX2:
            dc = dout * tl.load(aux2_ptr + off, mask=mask, other=0.0)
            if DAUX2:
                tl.store(daux2_ptr + off, dout * (cv + tl.load(aux_ptr + off, mask=mask, other=0.0)), mask=mask)
        else:
            dc = dout
        if DAUX:
            tl.store(daux_ptr + off, dc, mask=mask)
    elif EPILOGUE == 2:
        sp = tl.sigmoid(cv)
        sm = tl.sigmoid(-cv)
        sig_p = sp * sm
        sig_pp = sig_p * (sm - sp)
        if HAS_VEC:
            dc = dout * v * (sp + cv * sig_p)
            dv = dout * cv * sp
        else:
            dc = dout * (sp + cv * sig_p)
        if HAS_D2:
            dc += tl.load(dout2_ptr + off, mask=mask, other=0.0) * (2.0 * sig_p + cv * sig_pp)
        if HAS_D3:
            sig_ppp = sig_pp * (sm - sp) - 2.0 * sig_p * sig_p
            dc += tl.load(dout3_ptr + off, mask=mask, other=0.0) * (3.0 * sig_pp + cv * sig_ppp)
    elif EPILOGUE == 3:
        a = tl.load(aux_ptr + off, mask=mask, other=0.0)
        if HAS_VEC:
            dy = dout * v
            t = a * cv
            if HAS_SRC:
                t += tl.load(src_ptr + off, mask=mask, other=0.0)
            dv = dout * t
        else:
            dy = dout
        dc = dy * a
        if DAUX:
            tl.store(daux_ptr + off, dy * cv, mask=mask)
        if DSRC:
            tl.store(dsrc_ptr + off, dy, mask=mask)
        if HAS_D2:
            dc += tl.load(dout2_ptr + off, mask=mask, other=0.0)
        if HAS_D3:
            d3 = tl.load(dout3_ptr + off, mask=mask, other=0.0)
            dc += d3 * tl.load(aux2_ptr + off, mask=mask, other=0.0)
            if DAUX2:
                tl.store(daux2_ptr + off, d3 * cv, mask=mask)
    elif EPILOGUE == 4:
        z = cv + tl.load(aux_ptr + off, mask=mask, other=0.0)
        sp = tl.sigmoid(2.0 * z)
        sm = tl.sigmoid(-2.0 * z)
        t = sp - sm
        sech2 = 4.0 * sp * sm
        dz = dout * sech2
        dv = dout * t
        if HAS_D2:
            d2 = tl.load(dout2_ptr + off, mask=mask, other=0.0)
            dz -= 2.0 * d2 * t * sech2
            dv += d2 * sech2
        if ENERGY:
            de = tl.load(denergy_ptr + b)
            dz += de * t
            az = tl.abs(z)
            dv += de * (az + libdevice.log1p(tl.exp(-2.0 * az)) - 0.69314718056)
        dc = dz * v
        if DAUX:
            tl.store(daux_ptr + off, dc, mask=mask)
    else:
        dc = dout
    if SCALE_OUT:
        tl.store(dacc_ptr + off, dc * s, mask=mask)
        if DSOUT:
            tl.store(dsout_ptr + (tl.program_id(0) * B + b) * C + c, tl.sum(tl.where(mask, dc * acc, 0.0), axis=0),
                     mask=c_ok)
    else:
        tl.store(dacc_ptr + off, dc, mask=mask)
    if DVEC:
        tl.store(dvec_ptr + (tl.program_id(0) * B + b) * C + c, tl.sum(tl.where(mask, dv, 0.0), axis=0), mask=c_ok)


def _fixed(C_in, N):
    """The tile without autotuning: up to 64 output columns, 4096 tile elements, 32 or 16 input channels per step
    (whichever divides C_in), 4 warps, 3 stages."""
    block_n = min(64, max(16, triton.next_power_of_2(N)))
    return dict(BLOCK_M=4096 // block_n, BLOCK_N=block_n, BLOCK_K=32 if C_in % 32 == 0 else 16, num_warps=4,
                num_stages=3)


_epilogues = {"none": 0, "residual": 1, "swish": 2, "gain": 3, "head": 4}


def prepare(w, transposed=False, stride=1, padding=0):
    """Kernel layout (taps, C_in, N) of the Conv2d weight w (C_out, C_in, k, k): the k^2 taps with N = C_out, or with
    transposed=True the taps of the adjoint convolution (C_out -> C_in channels) with stride and padding as a sub-pixel
    convolution: output phase p = (py, px) and cell m give out[s m + p] = sum_t x[m + c - t] w[t, p], where c =
    (s - 1 + padding) // s and t runs over the T^2 taps that reach any phase; taps a phase does not use are zero, so
    N = s^2 C_in. Phase p uses the kernel rows ky = first[p] + s ty, stored at tap row ty + shift[p] (likewise in
    x). Differentiable in w."""
    if not transposed:
        return w.permute(2, 3, 1, 0).flatten(0, 1).contiguous()
    C_out, C_in, k, _ = w.shape
    index = _subpixel_index(k, stride, padding, w.device)
    T = index.shape[0]
    wt = torch.nn.functional.pad(w.flatten(2), (0, 1))[:, :, index]
    return wt.permute(2, 3, 0, 4, 5, 1).reshape(T * T, C_out, stride * stride * C_in).contiguous()


def _subpixel_index(k, stride, padding, device):
    """Index (T, T, s, s) into the flattened k x k kernel (k * k = the zero tap) of the sub-pixel weight of prepare:
    the tap (ty, tx) of phase (py, px)."""
    key = (k, stride, padding, device)
    if key not in _subpixel_indices:
        first = [(p + padding) % stride for p in range(stride)]
        shift = [(stride - 1 + padding) // stride - (p + padding) // stride for p in range(stride)]
        T = max(sh + -(-(k - f) // stride) for sh, f in zip(shift, first))
        index = torch.full((T, T, stride, stride), k * k, dtype=torch.long)
        for py, px, ty, tx in itertools.product(range(stride), range(stride), range(T), range(T)):
            ky = first[py] + stride * (ty - shift[py])
            kx = first[px] + stride * (tx - shift[px])
            if ty >= shift[py] and tx >= shift[px] and ky < k and kx < k:
                index[ty, tx, py, px] = ky * k + kx
        _subpixel_indices[key] = index.to(device)
    return _subpixel_indices[key]


_zeros = {}
_sms = {}
_subpixel_indices = {}


def _zero(device):
    if device not in _zeros:
        _zeros[device] = torch.zeros(1, device=device)
    return _zeros[device]


def _vector(v, dummy):
    """A per-sample channel vector (B or 1, C) as (tensor, batch stride), the dummy pointer if not given."""
    if v is None:
        return dummy, 0
    if v.stride(-1) != 1:
        v = v.contiguous()
    return v, (v.stride(0) if v.shape[0] > 1 else 0)


def _nhwc(t, fallback=None):
    return fallback if t is None else t.contiguous(memory_format=channels_last)


def _tf32():
    return tf32


class _Geometry:
    """Shapes of a convolution: C_in, C_out, N (output columns), T (taps per dimension), output size, the gather
    offset and the rows x cols of the GEMM rows."""

    def __init__(self, x, wt, stride, padding, transposed, output_size, input_precision=None):
        if input_precision not in (None, "ieee", "tf32"):
            raise ValueError("input_precision must be 'ieee', 'tf32', or None")
        self.tf32 = _tf32() if input_precision is None else input_precision == "tf32"
        self.device, self.dtype = x.device, x.dtype
        self.B, self.C_in, self.H_in, self.W_in = x.shape
        taps, _, self.N = wt.shape
        self.T = math.isqrt(taps)
        self.stride, self.padding, self.transposed = stride, padding, transposed
        # At most one quarter of the minimum 16-channel GEMM tile is populated in these cases.
        direct = stride == 1 and self.T == 3 and not self.tf32 and not autotune and x.dtype == torch.float32
        self.small_input = direct and self.C_in <= 4
        self.small_output = direct and not self.small_input and self.N <= 4
        if transposed:
            self.C_out = self.N // (stride * stride)
            self.H_out, self.W_out = output_size
            self.offset = (stride - 1 + padding) // stride
            self.rows, self.cols = -(-self.H_out // stride), -(-self.W_out // stride)
        else:
            self.C_out = self.N
            self.H_out = (self.H_in + 2 * padding - self.T) // stride + 1
            self.W_out = (self.W_in + 2 * padding - self.T) // stride + 1
            self.offset = -padding
            self.rows, self.cols = self.H_out, self.W_out

    def constexprs(self):
        return dict(TAPS=self.T, STRIDE=self.stride, TRANSPOSED=self.transposed, ALIGN_IN=math.gcd(self.C_in, 16),
                    ALIGN_OUT=math.gcd(self.C_out, 16))

    def args(self):
        return (self.C_in, self.C_out, self.N, self.H_in, self.W_in, self.H_out, self.W_out, self.offset)

    def empty(self, like=None):
        return torch.empty((self.B, self.C_out, self.H_out, self.W_out),
                           device=self.device if like is None else like.device,
                           dtype=self.dtype if like is None else like.dtype,
                           memory_format=channels_last)


def _launch(geo, x, wt, scale_out, epilogue, aux, aux2, src, vec, out, out2, out3, energy, acc):
    """The forward kernel on channels_last x into the given buffers (out2, out3, energy, acc optional)."""
    if geo.small_input or geo.small_output:
        return _launch_small(geo, x, wt, scale_out, epilogue, aux, aux2, src, vec, out, out2, out3, energy, acc)
    s_out, sout_bs = _vector(scale_out, out)
    v, vec_bs = _vector(vec, out)
    config = {} if autotune else _fixed(geo.C_in, geo.N)
    grid = lambda meta: (triton.cdiv(geo.rows * geo.cols, meta["BLOCK_M"]), triton.cdiv(geo.N, meta["BLOCK_N"]),
                         geo.B)
    (_tuned if autotune else _conv_kernel)[grid](
        x, wt, s_out, _nhwc(aux, out), _nhwc(aux2, out), _nhwc(src, out), v, out, out if out2 is None else out2,
        out if out3 is None else out3, _zero(x.device) if energy is None else energy, out if acc is None else acc,
        *geo.args(), sout_bs, vec_bs, **geo.constexprs(), SCALE_OUT=scale_out is not None,
        EPILOGUE=_epilogues[epilogue], HAS_SRC=src is not None, HAS_AUX2=aux2 is not None, HAS_VEC=vec is not None,
        STORE2=out2 is not None, STORE3=out3 is not None, ENERGY=energy is not None, STORE_ACC=acc is not None,
        TF32=geo.tf32, **config)


def _launch_small(geo, x, wt, scale_out, epilogue, aux, aux2, src, vec, out, out2, out3, energy, acc):
    """Direct FP32 kernels share the usual epilogues and output layout; only the input stencil accepts strides."""
    s, sb = _vector(scale_out, out)
    v, vb = _vector(vec, out)
    pointers = (x, wt, s, _nhwc(aux, out), _nhwc(aux2, out), _nhwc(src, out), v, out,
                out if out2 is None else out2, out if out3 is None else out3,
                _zero(x.device) if energy is None else energy, out if acc is None else acc)
    flags = dict(TRANSPOSED=geo.transposed, SCALE=scale_out is not None, EP=_epilogues[epilogue],
                 HAS_SRC=src is not None, HAS_A2=aux2 is not None, HAS_V=vec is not None,
                 ST2=out2 is not None, ST3=out3 is not None, ENERGY=energy is not None, STORE_RAW=acc is not None)
    sizes = (geo.C_in, geo.N, geo.H_in, geo.W_in, geo.H_out, geo.W_out, geo.offset, sb, vb)
    if geo.small_input:
        config = _fixed(geo.C_in, geo.N)
        bm, bn = config['BLOCK_M'], config['BLOCK_N']
        _small_input_kernel[(triton.cdiv(geo.H_out * geo.W_out, bm), triton.cdiv(geo.N, bn), geo.B)](
            *pointers, *sizes, *x.stride(), **flags, BM=bm, BN=bn, num_warps=4)
    else:
        _small_output_kernel[(triton.cdiv(geo.H_out * geo.W_out, 32) * geo.N, geo.B)](
            *pointers, *sizes, **flags, BM=32, BK=min(128, triton.next_power_of_2(geo.C_in)), num_warps=4)


def _weight_grad(geo, x, g):
    """Gradient of the prepared weight (taps, C_in, N) from channels_last x and the gradient g of the raw GEMM
    output: partial sums over groups of row chunks (about four programs per SM), reduced in torch. Tiles up to
    64 x 64 channels; the chunk of rows, warps and stages measured per tile and precision (not per size)."""
    device = x.device
    if device not in _sms:
        _sms[device] = torch.cuda.get_device_properties(device).multi_processor_count
    if geo.stride == 1 and min(geo.C_in, geo.N) == 1 and not geo.tf32 and x.dtype == torch.float32:
        return _vector_weight_grad(geo, x, g, _sms[device])
    tf32 = geo.tf32
    block_ci = max(16, min(64, triton.next_power_of_2(geo.C_in)))
    block_n = max(16, min(64, triton.next_power_of_2(geo.N)))
    if block_ci == 64 and block_n == 64:
        block_p, warps, stages = 32, 4, 3
    else:
        block_p, warps, stages = (64, 4, 2) if tf32 else (32, 2, 4)
    if not tf32 and geo.stride > 1 and not geo.transposed and block_ci < block_n:
        # Wide output tiles amortize the strided gather across more pixels without a large accumulator tile.
        block_p, warps, stages = 64, 4, 3
    ci_blocks, n_blocks = triton.cdiv(geo.C_in, block_ci), triton.cdiv(geo.N, block_n)
    taps = geo.T * geo.T
    total = geo.B * geo.rows * geo.cols
    chunks = triton.cdiv(total, block_p)
    groups = max(1, min(chunks, -(-4 * _sms[device] // (taps * ci_blocks * n_blocks))))
    dw = torch.empty((groups, taps, geo.C_in, geo.N), device=device, dtype=x.dtype)
    _weight_grad_kernel[(groups * taps * ci_blocks * n_blocks,)](
        x, g, dw, *geo.args(), total, chunks, groups, ci_blocks, n_blocks, **geo.constexprs(), TF32=tf32,
        BLOCK_P=block_p, BLOCK_CI=block_ci, BLOCK_N=block_n, num_warps=warps, num_stages=stages)
    return dw.sum(0)


def _vector_weight_grad(geo, x, g, sms):
    """The scalar-channel case has no padded output matrix; split-K partials retain deterministic reduction."""
    big = max(geo.C_in, geo.N)
    block = min(32, triton.next_power_of_2(big))
    blocks = triton.cdiv(big, block)
    total = geo.B * geo.H_out * geo.W_out
    chunks = triton.cdiv(total, 128)
    taps = geo.T * geo.T
    groups = max(1, min(chunks, triton.cdiv(4 * sms, taps * blocks)))
    dw = torch.empty((groups, taps, geo.C_in, geo.N), device=x.device, dtype=x.dtype)
    _vector_weight_grad_kernel[(groups * taps * blocks,)](
        x, g, dw, geo.C_in, geo.N, geo.H_in, geo.W_in, geo.H_out, geo.W_out, geo.offset, total, chunks, groups,
        TAPS=geo.T, TRANSPOSED=geo.transposed, SCALAR_INPUT=geo.C_in < geo.N,
        P=128, C=block, BLOCKS=blocks, num_warps=4)
    return dw.sum(0)


def _epilogue_backward(geo, epilogue, acc, dout, dout2, dout3, denergy, scale_out, vec, aux, aux2, src, needs):
    """dacc and the gradients of aux, aux2, src, scale_out and vec (None where not needed); acc is the raw GEMM
    tile where the epilogue's backward needs it, any out-shaped tensor otherwise."""
    B, C, HW = geo.B, geo.C_out, geo.H_out * geo.W_out
    need_aux, need_aux2, need_src, need_sout, need_vec = needs
    dacc = torch.empty_like(dout)
    # Without channel scaling, residual and head epilogues have identical convolution and auxiliary gradients.
    alias_aux = need_aux and scale_out is None and epilogue in ("residual", "head")
    daux = dacc if alias_aux else (torch.empty_like(dout) if need_aux else None)
    daux2 = torch.empty_like(dout) if need_aux2 else None
    dsrc = torch.empty_like(dout) if need_src else None
    block_p, block_c = 128, min(32, triton.next_power_of_2(C))
    pixel_blocks = triton.cdiv(HW, block_p)
    dsout = torch.empty((pixel_blocks, B, C), device=dout.device, dtype=dout.dtype) if need_sout else None
    dvec = torch.empty((pixel_blocks, B, C), device=dout.device, dtype=dout.dtype) if need_vec else None
    s_out, sout_bs = _vector(scale_out, dout)
    v, vec_bs = _vector(vec, dout)
    d = lambda t: dout if t is None else t
    _epilogue_backward_kernel[(pixel_blocks, triton.cdiv(C, block_c), B)](
        acc, dout, d(dout2), d(dout3), d(denergy), s_out, _nhwc(aux, dout), _nhwc(aux2, dout), _nhwc(src, dout), v,
        dacc, d(daux), d(daux2), d(dsrc), d(dsout), d(dvec), B, C, HW, sout_bs, vec_bs, EPILOGUE=_epilogues[epilogue],
        SCALE_OUT=scale_out is not None, HAS_SRC=src is not None, HAS_AUX2=aux2 is not None, HAS_VEC=vec is not None,
        HAS_D2=dout2 is not None, HAS_D3=dout3 is not None, ENERGY=denergy is not None, DAUX=need_aux and not alias_aux,
        DAUX2=need_aux2, DSRC=need_src, DSOUT=need_sout, DVEC=need_vec, ALIGN=math.gcd(C, 16), BLOCK_P=block_p,
        BLOCK_C=block_c, num_warps=4)
    reduce = lambda p, like: None if p is None else (p.sum(0) if like.shape[0] > 1 else p.sum((0, 1), keepdim=True)[0])
    return dacc, daux, daux2, dsrc, reduce(dsout, scale_out), reduce(dvec, vec)


class _ConvFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wt, partner, scale_out, vec, aux, aux2, src, geo, epilogue, store2, store3, energy):
        x = x if geo.small_input else _nhwc(x)
        out = geo.empty(x)
        out2 = geo.empty(x) if store2 else None
        out3 = geo.empty(x) if store3 else None
        e = torch.zeros(geo.B, device=x.device, dtype=x.dtype) if energy else None
        need_acc = epilogue in ("swish", "gain", "head") or (epilogue == "residual" and aux2 is not None) \
            or (scale_out is not None and scale_out.requires_grad)
        acc = geo.empty(x) if need_acc else None
        _launch(geo, x, wt, scale_out, epilogue, aux, aux2, src, vec, out, out2, out3, e, acc)
        # Input values are needed only for weight gradients; plain residual derivatives do not read aux.
        saved_x = x if ctx.needs_input_grad[1] else None
        saved_partner = partner if ctx.needs_input_grad[0] else None
        saved_aux = None if epilogue == "residual" and aux2 is None else aux
        ctx.save_for_backward(saved_x, saved_partner, scale_out, vec, saved_aux, aux2, src, acc)
        ctx.geo, ctx.epilogue, ctx.flags = geo, epilogue, (store2, store3, energy)
        return tuple(t for t in (out, out2, out3, e) if t is not None)

    @staticmethod
    def backward(ctx, *grads):
        x, partner, scale_out, vec, aux, aux2, src, acc = ctx.saved_tensors
        geo, epilogue, (store2, store3, energy) = ctx.geo, ctx.epilogue, ctx.flags
        grads = iter(grads)
        dout = next(grads)
        dout2 = _nhwc(next(grads)) if store2 else None
        dout3 = _nhwc(next(grads)) if store3 else None
        denergy = next(grads).contiguous() if energy else None
        dout = geo.empty().zero_() if dout is None else _nhwc(dout)
        need_x, need_w, _, need_sout, need_vec, need_aux, need_aux2, need_src = ctx.needs_input_grad[:8]
        if epilogue == "none" and scale_out is None:
            dacc, daux, daux2, dsrc, dsout, dvec = dout, None, None, None, None, None
        elif epilogue == "residual" and scale_out is None and aux2 is None and vec is None and src is None:
            # A plain addition passes the incoming gradient to both branches without a kernel or copies.
            dacc, daux, daux2, dsrc, dsout, dvec = dout, dout if need_aux else None, None, None, None, None
        else:
            dacc, daux, daux2, dsrc, dsout, dvec = _epilogue_backward(
                geo, epilogue, dout if acc is None else acc, dout, dout2, dout3, denergy, scale_out, vec, aux, aux2,
                src, (need_aux, need_aux2, need_src, need_sout, need_vec))
        dx = conv(dacc, partner, geo.stride, geo.padding, not geo.transposed, (geo.H_in, geo.W_in),
                  input_precision="tf32" if geo.tf32 else "ieee") if need_x \
            else None
        dwt = _weight_grad(geo, _nhwc(x), dacc) if need_w else None
        return dx, dwt, None, dsout, dvec, daux, daux2, dsrc, None, None, None, None, None


def conv(x, wt, stride=1, padding=0, transposed=False, output_size=None, scale_out=None, epilogue="none",
         aux=None, aux2=None, src=None, vec=None, out=None, store2=False, store3=False, energy=False, partner=None,
         input_precision=None, out3=None):
    """Convolution of x (B, C_in, H, W) with a prepared weight wt (or with transposed=True the adjoint, to output_size)
    with zero padding and a fused epilogue (see the module docstring). Returns out (channels_last), or the tuple
    (out, out2, out3, energy) with None for the ones not requested if store2, store3 or energy is set. Without grad,
    out is written into the given channels_last buffer out (may alias aux). out3 can likewise supply the
    channels_last buffer for a requested third output; it may alias an elementwise epilogue input such as aux2.
    Under autograd new tensors are returned and output buffers are ignored. partner, the prepared weight of the
    opposite direction, is needed for the input gradient. input_precision
    ("ieee" or "tf32") overrides the module default for this call and its autograd backward."""
    geo = _Geometry(x, wt, stride, padding, transposed, output_size, input_precision)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, wt, scale_out, vec, aux, aux2,
                                                                                    src)):
        results = iter(_ConvFunction.apply(x, wt, partner, scale_out, vec, aux, aux2, src, geo, epilogue, store2,
                                           store3, energy))
        out, out2, out3, e = (next(results) if flag else None for flag in (True, store2, store3, energy))
    else:
        x = x if geo.small_input else _nhwc(x)
        out = geo.empty(x) if out is None else out
        out2 = geo.empty(x) if store2 else None
        out3 = (geo.empty(x) if out3 is None else out3) if store3 else None
        e = torch.zeros(geo.B, device=x.device, dtype=x.dtype) if energy else None
        _launch(geo, x, wt, scale_out, epilogue, aux, aux2, src, vec, out, out2, out3, e, None)
    return (out, out2, out3, e) if store2 or store3 or energy else out


@triton.jit
def _blur_kernel(x_ptr, aux_ptr, out_ptr, C, H_in, W_in, H_out, W_out, PAD: tl.constexpr, HAS_AUX: tl.constexpr,
                 ALIGN: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_X: tl.constexpr):
    """out = binomial 5x5 blur of x (zero padding PAD) [+ aux] on a tile of BLOCK_P // BLOCK_X rows x BLOCK_X columns x
    BLOCK_C channels."""
    b = tl.program_id(2)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    pix = tl.arange(0, BLOCK_P)
    tiles_x = tl.cdiv(W_out, BLOCK_X)
    oy = tl.program_id(0) // tiles_x * (BLOCK_P // BLOCK_X) + pix // BLOCK_X
    ox = tl.program_id(0) % tiles_x * BLOCK_X + pix % BLOCK_X
    pix_ok = (oy < H_out) & (ox < W_out)
    c_ok = tl.max_constancy(c < C, ALIGN)
    acc = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32)
    for tap in tl.static_range(25):
        j = tap // 5
        i = tap % 5
        wj = 1.0 if (j == 0) | (j == 4) else (4.0 if (j == 1) | (j == 3) else 6.0)
        wi = 1.0 if (i == 0) | (i == 4) else (4.0 if (i == 1) | (i == 3) else 6.0)
        iy = oy - PAD + j
        ix = ox - PAD + i
        ok = pix_ok & (iy >= 0) & (iy < H_in) & (ix >= 0) & (ix < W_in)
        row = tl.multiple_of(((b * H_in + iy) * W_in + ix) * C, ALIGN)
        acc += (wj * wi / 256.0) * tl.load(x_ptr + row[:, None] + c[None, :], mask=ok[:, None] & c_ok[None, :],
                                          other=0.0)
    out_row = tl.multiple_of(((b * H_out + oy) * W_out + ox) * C, ALIGN)
    out_offset = out_row[:, None] + c[None, :]
    mask = pix_ok[:, None] & c_ok[None, :]
    if HAS_AUX:
        acc += tl.load(aux_ptr + out_offset, mask=mask, other=0.0)
    tl.store(out_ptr + out_offset, acc, mask=mask)


def _blur(x, padding, aux, out):
    B, C, H_in, W_in = x.shape
    H_out, W_out = H_in + 2 * padding - 4, W_in + 2 * padding - 4
    if out is None:
        out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype, memory_format=channels_last)
    block_c = min(32, triton.next_power_of_2(C))
    _blur_kernel[(triton.cdiv(H_out, 8) * triton.cdiv(W_out, 16), triton.cdiv(C, block_c), B)](
        x, _nhwc(aux, out), out, C, H_in, W_in, H_out, W_out, PAD=padding, HAS_AUX=aux is not None,
        ALIGN=math.gcd(C, 16), BLOCK_P=128, BLOCK_C=block_c, BLOCK_X=16, num_warps=8)
    return out


class _BlurFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, aux, padding):
        ctx.padding = padding
        return _blur(_nhwc(x), padding, aux, None)

    @staticmethod
    def backward(ctx, dout):
        dout = _nhwc(dout)
        return _blur(dout, 4 - ctx.padding, None, None) if ctx.needs_input_grad[0] else None, \
            dout if ctx.needs_input_grad[1] else None, None


def blur(x, padding, aux=None, out=None):
    """Depthwise 5x5 binomial blur ([1, 4, 6, 4, 1] / 16 in each direction, its adjoint is the blur with padding
    4 - padding) of x (B, C, H, W) with zero padding, output (H + 2 padding - 4, W + 2 padding - 4) in channels_last,
    plus aux; without grad written into out (may alias aux). Tiles of 8 x 16 pixels and up to 32 channels."""
    if torch.is_grad_enabled() and (x.requires_grad or (aux is not None and aux.requires_grad)):
        return _BlurFunction.apply(x, aux, padding)
    return _blur(_nhwc(x), padding, aux, out)
