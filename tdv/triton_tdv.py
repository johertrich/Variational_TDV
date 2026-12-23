"""TDV energy, gradient and Hessian-vector product entirely on the Triton convolutions of triton_conv (dense
microblocks): the sigma gains enter as per-sample channel scales applied in the epilogues (the input-channel scale of
a convolution when its input is stored), one path for shared and per-sample sigma; the elementwise work (swish and
its derivatives, gains, residuals, the tanh head and the energy reduction) runs in the convolution epilogues,
residual sums are accumulated in place. Intermediates live in channels_last memory, results are returned
contiguous. Under grad mode everything is differentiable with respect to x and the model parameters (the
convolutions run as autograd functions with Triton backward kernels, the prepared weights are rebuilt from the
parameters), so parameter gradients of grad R and of the HVP are first-order backward passes."""
import contextlib

import torch
from torch.nn.utils import parametrize

from .triton_conv import blur, conv, prepare

__all__ = ["fn", "grad", "grad_energy", "hvp_setup", "hvp_apply"]


def _weights(model):
    """Prepared weights (forward, transposed) per convolution, cached by parameter version without grad and rebuilt
    with grad when the parameters need gradients."""
    live = torch.is_grad_enabled() and any(p.requires_grad for p in model.parameters())
    if not live:
        key = tuple((p.data_ptr(), p._version) for p in model.parameters())
        cached = model.__dict__.get("_triton_weights")
        if cached is not None and cached[0] == key:
            return cached[1]
    with contextlib.nullcontext() if live else torch.no_grad(), parametrize.cached():
        weights = {"K1": (prepare(model.K1.weight), prepare(model.K1.weight, True, padding=1))}
        for i, macro in enumerate(model.mb):
            for j, blocks in enumerate(macro.mb):
                for k, micro in enumerate(blocks):
                    weights[i, j, k] = tuple(prepare(c.weight, t, padding=1) for c in (micro.conv1, micro.conv2)
                                             for t in (False, True))
            for j, (down, up) in enumerate(zip(macro.conv_down, macro.conv_up)):
                for name, module in (("down", down), ("up", up)):
                    w = module.parametrizations.weight.original
                    weights[i, name, j] = (prepare(w), prepare(w, True, stride=2))
    if not live:
        model.__dict__["_triton_weights"] = (key, weights)
    return weights


def _outputs(result):
    return result if isinstance(result, tuple) else (result, None, None, None)


class _Context:
    def __init__(self, model, x, sigma):
        cache, factor, factor_2 = model._get_factors(sigma)
        self.model = model
        self.weights = _weights(model)
        self.cache = cache
        self.alpha = factor.view(-1, model.num_features) / model.num_features
        self.f2_out = factor_2.view(-1, 1).expand(-1, model.num_features).contiguous()
        self.f2_in = factor_2.view(-1, 1).expand(-1, x.shape[1]).contiguous()

    def scales(self, micro):
        slice_dim = self.model.sigma_interpolator.slice_dim
        return slice_dim(self.cache, micro.emb_key_b), slice_dim(self.cache, micro.emb_key_a)

    def blocks(self):
        """Forward order of the microblocks and resamplings: ("block", i, j, k) and ("down"/"up", i, j)."""
        S = self.model.num_scales
        for i in range(self.model.num_mb):
            for j in range(S):
                yield "block", i, j, 0
                if j < S - 1:
                    yield "down", i, j, None
            for j in reversed(range(S - 1)):
                yield "up", i, j, None
                yield "block", i, j, 1


def _resample(ctx, kind, i, j, xs, adjoint, input_precision=None):
    """The 7x7 stride-2 resampling weight is the 3x3 weight convolved with the 5x5 binomial blur: down = 3x3 stride-2
    convolution of the input blurred on the grid extended by one pixel, up = its adjoint."""
    wf, wT = ctx.weights[i, kind, j]
    if (kind == "down") != adjoint:
        z = blur(xs[j], padding=3)
        if xs[j + 1] is None:
            xs[j + 1] = conv(z, wf, stride=2, partner=wT, input_precision=input_precision)
        else:
            xs[j + 1] = conv(z, wf, stride=2, epilogue="residual", aux=xs[j + 1], out=xs[j + 1], partner=wT,
                             input_precision=input_precision)
    else:
        H, W = xs[j].shape[2:]
        u = conv(xs[j + 1], wT, stride=2, transposed=True, output_size=(H + 2, W + 2), partner=wf,
                 input_precision=input_precision)
        xs[j] = blur(u, padding=1, aux=xs[j], out=xs[j])


def _forward(ctx, x, gains, curv, energy=False, input_precision=None):
    """z = wPsi(Wx) with the head fused into the last convolution: returns p = tanh(z) alpha, pdot_scale =
    sech^2(z) alpha if curv, the per-block saved (swish', swish'') of the gains, and R(x) per sample if energy."""
    model = ctx.model
    wf, wT = ctx.weights["K1"]
    xs = [conv(x, wf, padding=1, scale_out=ctx.f2_out, partner=wT, input_precision=input_precision)] \
        + [None] * (model.num_scales - 1)
    saved = {}
    order = list(ctx.blocks())
    for n, (kind, i, j, k) in enumerate(order):
        if kind != "block":
            _resample(ctx, kind, i, j, xs, adjoint=False, input_precision=input_precision)
            continue
        micro = model.mb[i].mb[j][k]
        w1f, w1T, w2f, w2T = ctx.weights[i, j, k]
        s_in, s_out = ctx.scales(micro)
        a, a_p, a_pp, _ = _outputs(conv(xs[j], w1f, padding=1, scale_out=s_in, epilogue="swish", vec=s_out,
                                        store2=gains, store3=curv, partner=w1T, input_precision=input_precision))
        saved[i, j, k] = (a_p, a_pp)
        if n == len(order) - 1:
            p, pdot_scale, _, e = _outputs(conv(a, w2f, padding=1, epilogue="head", aux=xs[j], vec=ctx.alpha,
                                                store2=curv, energy=energy, out=xs[j], partner=w2T,
                                                input_precision=input_precision))
            return p, pdot_scale, saved, e
        xs[j] = conv(a, w2f, padding=1, epilogue="residual", aux=xs[j], out=xs[j], partner=w2T,
                     input_precision=input_precision)
        del a


def _backward(ctx, g, saved, srcs=None, curvature=False, input_precision=None,
              consume_saved=False, consume_srcs=False):
    """J^T g through wPsi(W .) (g is overwritten without grad), with the network-curvature sources srcs injected;
    with curvature, also the per-block weights ct = swish'' * adjoint for the HVP. Consume flags transfer ownership
    of temporary dictionaries: release entries after use and reuse their buffers without autograd. During setup,
    keep saved gains and replace the consumed curvature buffers with ct. Borrowed HVP setup tensors stay intact."""
    model = ctx.model
    gs = [g] + [None] * (model.num_scales - 1)
    cts = {}
    for kind, i, j, k in reversed(list(ctx.blocks())):
        if kind != "block":
            _resample(ctx, kind, i, j, gs, adjoint=True, input_precision=input_precision)
            continue
        micro = model.mb[i].mb[j][k]
        w1f, w1T, w2f, w2T = ctx.weights[i, j, k]
        s_in, s_out = ctx.scales(micro)
        a_p, a_pp = saved[i, j, k]
        if consume_saved:
            if curvature:
                saved[i, j, k] = (a_p, None)
            else:
                del saved[i, j, k]
        source = None if srcs is None else (srcs.pop((i, j, k)) if consume_srcs else srcs[i, j, k])
        reuse = source if consume_srcs else (a_p if consume_saved and not curvature else None)
        shape = gs[j].shape[2:]
        t, _, ct, _ = _outputs(conv(gs[j], w2T, padding=1, transposed=True, output_size=shape, scale_out=s_out,
                                    epilogue="gain", aux=a_p, src=source, out=reuse,
                                    out3=a_pp if consume_saved and curvature else None,
                                    aux2=a_pp if curvature else None, store3=curvature, vec=s_in, partner=w2f,
                                    input_precision=input_precision))
        if curvature:
            cts[i, j, k] = ct
        gs[j] = conv(t, w1T, padding=1, transposed=True, output_size=shape, epilogue="residual", aux=gs[j], out=gs[j],
                     partner=w1f, input_precision=input_precision)
        del t, source, a_p, a_pp, reuse
    wf, wT = ctx.weights["K1"]
    grad = conv(gs[0], wT, padding=1, transposed=True, output_size=gs[0].shape[2:], scale_out=ctx.f2_in, partner=wf,
                input_precision=input_precision)
    return grad.contiguous(), cts


def _jvp(ctx, v, saved, cts, pdot_scale, input_precision=None):
    """pdot = pdot_scale * J v (with the factor_2 of W) and the network-curvature sources ct * q per block."""
    model = ctx.model
    wf, wT = ctx.weights["K1"]
    xs = [conv(v, wf, padding=1, scale_out=ctx.f2_out, partner=wT, input_precision=input_precision)] \
        + [None] * (model.num_scales - 1)
    srcs = {}
    order = list(ctx.blocks())
    for n, (kind, i, j, k) in enumerate(order):
        if kind != "block":
            _resample(ctx, kind, i, j, xs, adjoint=False, input_precision=input_precision)
            continue
        micro = model.mb[i].mb[j][k]
        w1f, w1T, w2f, w2T = ctx.weights[i, j, k]
        s_in, s_out = ctx.scales(micro)
        t, _, srcs[i, j, k], _ = _outputs(conv(xs[j], w1f, padding=1, scale_out=s_in, epilogue="gain",
                                               aux=saved[i, j, k][0], aux2=cts[i, j, k], vec=s_out, store3=True,
                                               partner=w1T, input_precision=input_precision))
        last = n == len(order) - 1
        xs[j] = conv(t, w2f, padding=1, epilogue="residual", aux=xs[j], aux2=pdot_scale if last else None, out=xs[j],
                     partner=w2T, input_precision=input_precision)
        del t
    return xs[0], srcs


def fn(model, x, sigma):
    """R(x) per sample."""
    ctx = _Context(model, x, sigma)
    return _forward(ctx, x, gains=False, curv=False, energy=True)[3]


def grad(model, x, sigma):
    ctx = _Context(model, x, sigma)
    p, _, saved, _ = _forward(ctx, x, gains=True, curv=False)
    return _backward(ctx, p, saved, consume_saved=True)[0]


def grad_energy(model, x, sigma):
    ctx = _Context(model, x, sigma)
    p, _, saved, energy = _forward(ctx, x, gains=True, curv=False, energy=True)
    return energy, _backward(ctx, p, saved, consume_saved=True)[0]


def hvp_setup(model, x, sigma):
    """Everything of the HVP at (x, sigma) that does not depend on v; ctx["grad"] is grad R(x, sigma)."""
    ctx = _Context(model, x, sigma)
    p, pdot_scale, saved, _ = _forward(ctx, x, gains=True, curv=True, input_precision="ieee")
    grad_x, cts = _backward(ctx, p, saved, curvature=True, input_precision="ieee", consume_saved=True)
    return {"ctx": ctx, "saved": saved, "cts": cts, "pdot_scale": pdot_scale, "grad": grad_x}


def hvp_apply(v, setup, *, input_precision="ieee"):
    """H v at the setup's state. TF32 is an explicit approximation, independent of autograd mode; the setup is
    reused unchanged, and no global precision flags are modified."""
    ctx = setup["ctx"]
    pdot, srcs = _jvp(ctx, v, setup["saved"], setup["cts"], setup["pdot_scale"], input_precision=input_precision)
    return _backward(ctx, pdot, setup["saved"], srcs=srcs, input_precision=input_precision, consume_srcs=True)[0]
