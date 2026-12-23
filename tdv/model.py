import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepinv.optim import Prior
from torch.nn.utils import parametrize
if torch.cuda.is_available():
    from . import triton_tdv
from .conv import *

__all__ = ["TDV", "tdv_config"]


def tdv_config(model_type, num_scales=3, backend="eager"):
    """Load a TDV profile; sigma bounds in configs.json are fractions of 255."""
    with Path(__file__).with_name("configs.json").open() as config_file:
        config = json.load(config_file)["color" if model_type == "color" else "gray"]
    config.update(num_scales=num_scales, backend=backend)
    return config


class TDV(Prior):
    """
    Total Deep Variation (TDV) regularizer. fn, grad and hvp run on the torch modules below (backend == "eager",
    the default) or, for float32 CUDA inputs with backend == "triton" (also under autograd), on the Triton kernels of
    triton_tdv; training uses the Triton backend. The attribute can be switched at any time.
    """

    def __init__(
        self,
        in_channels=1,
        num_features=32,
        multiplier=1,
        num_mb=3,
        num_scales=3,
        zero_mean=True,
        normalize_filters=False,
        mlp_hidden=64,
        mlp_n_freq=8,
        sigma_min=1.0 / 255,
        sigma_max=30.0 / 255,
        backend="eager",
    ):
        super().__init__()

        self.num_features = num_features
        self.multiplier = multiplier
        self.num_mb = num_mb
        self.zero_mean = zero_mean
        self.num_scales = num_scales
        self.normalize_filters = normalize_filters

        # construct regularizer
        self.K1 = Conv2d(  # Note: W (convolution, inflation)
            in_channels,
            self.num_features,
            kernel_size=3,
            zero_mean=self.zero_mean,
            normalize_filters=True,
            bias=False,
        )

        self.mb = nn.ModuleList(
            [  # Note: Ψ (multi-scale CNN)
                MacroBlock(
                    self.num_features,
                    num_scales=self.num_scales,
                    normalize_filters=self.normalize_filters,
                    multiplier=self.multiplier,
                )
                for _ in range(self.num_mb)
            ]
        )

        # noiselevel conditioning
        self.sigma_interpolator = MLPSigmaConditioner()
        self.sigma_interpolator.register("alpha", num_features, init=math.log(0.01))
        self.sigma_interpolator.register("scale", 1, init=0.0)

        for i, macro in enumerate(self.mb):
            for j, module_list in enumerate(macro.mb):
                for k, micro in enumerate(module_list):
                    key_a = f"mb{i}_s{j}_b{k}_a"
                    key_b = f"mb{i}_s{j}_b{k}_b"
                    self.sigma_interpolator.register(key_a, micro.num_features)
                    self.sigma_interpolator.register(key_b, micro.num_features)
                    micro.emb_key_a = key_a
                    micro.emb_key_b = key_b

        self.sigma_interpolator.build(
            hidden=mlp_hidden,
            n_freq=mlp_n_freq,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )

        self.backend = backend

    def _triton(self, x):
        return self.backend == "triton" and x.is_cuda and x.dtype == torch.float32

    def _get_factors(self, sigma):
        cache = self.sigma_interpolator(sigma)
        factor = self.sigma_interpolator.slice_dim(cache, "alpha").view(
            -1, self.num_features, 1, 1
        )
        factor_2 = self.sigma_interpolator.slice_dim(cache, "scale").view(-1, 1, 1, 1)
        return cache, factor, factor_2

    def energy(self, x, sigma=None):  # Note: 𝜓(wΨ(Wx)), the per-pixel map (eager only)
        with parametrize.cached():
            return self._energy_core(x, sigma)

    def fn(self, x, sigma=None):  # Note: ⟨1,ψ(...)⟩
        if self._triton(x):
            return triton_tdv.fn(self, x, sigma)
        return self.energy(x, sigma).sum(dim=(1, 2, 3))

    def grad(self, x, get_energy=False, sigma=None):
        if self._triton(x):
            return triton_tdv.grad_energy(self, x, sigma) if get_energy else triton_tdv.grad(self, x, sigma)
        with parametrize.cached():
            return (self._grad_energy_core if get_energy else self._grad_core)(x, sigma)

    def hvp(self, x, sigma, v, ctx=None, *, input_precision="ieee"):
        """Hessian-vector product; input_precision optionally selects 'ieee' or approximate 'tf32' for the Triton
        application only. Triton setup always uses IEEE; the eager backend retains its default precision."""
        # Exact Hessian-vector product. Pass ctx back on repeated calls at fixed (x, sigma) to reuse the per-x
        # caches (gains and curvature weight ct); ctx["grad"] holds ∇R(x, sigma), a free byproduct of the setup.
        if self._triton(x):
            if ctx is None:
                ctx = triton_tdv.hvp_setup(self, x, sigma)
            return triton_tdv.hvp_apply(v, ctx, input_precision=input_precision), ctx
        with parametrize.cached():
            if ctx is None:
                ctx = self._hvp_setup(x, sigma)
            return self._hvp_apply(v, ctx), ctx

    def _hvp_setup(self, x, sigma):
        # Forward-over-reverse HVP. Precompute everything that depends on x but not
        # on v: the activation slope folded into pdot_scale, the cached reverse-mode
        # adjoint activations, and the network-curvature weight saved_ct = curv ⊙ adj.
        cache, factor, factor_2 = self._get_factors(sigma)
        z, saved, saved_curv = self._transformation(
            factor_2 * x, cache, compute_curv=True
        )
        sp = torch.sigmoid(2.0 * z)
        sm = torch.sigmoid(-2.0 * z)  # == 1 - sp, but cancellation-free
        tanh_z = sp - sm
        p = tanh_z * factor / self.num_features
        # the reverse pass also yields the input gradient, i.e. ∇R(x) up to factor_2
        grad_in, saved_adj = self._transformation_T(p, saved, cache_adj=True)
        sech2 = 4.0 * sp * sm
        return {
            "factor_2_sq": factor_2 * factor_2,
            "grad": factor_2 * grad_in,
            "pdot_scale": sech2 * factor / self.num_features,
            "saved": saved,
            "saved_ct": _mul_nested(saved_curv, saved_adj),
        }

    def _hvp_apply(self, v, ctx):
        # Gauss–Newton term  Jᵀ(pdot_scale ⊙ J v)  plus the per-block network
        # curvature injected via saved_ct in the reverse, scaled by factor_2².
        zdot, saved_q = self._transformation_jvp(v, ctx["saved"])
        pdot = ctx["pdot_scale"] * zdot
        srcs = _mul_nested(ctx["saved_ct"], saved_q)
        gdot = self._transformation_T(pdot, ctx["saved"], srcs=srcs)
        return ctx["factor_2_sq"] * gdot

    def _energy_core(self, x, sigma):  # Note: 𝜓(wΨ(Wx))
        cache, factor, factor_2 = self._get_factors(sigma)
        x, _, _ = self._transformation(factor_2 * x, cache, compute_gains=False)
        return self._potential(x) * factor / self.num_features

    def _grad_core(self, x, sigma):
        # Note: ∇𝑅(x) = Σ W^T_j 𝜓′_j (W_j x)
        # Here: W = wΨ(Wx) = _transformation
        cache, factor, factor_2 = self._get_factors(sigma)
        x, saved, _ = self._transformation(factor_2 * x, cache)
        x = torch.tanh(x) * factor / self.num_features
        return factor_2 * self._transformation_T(x, saved)

    def _grad_energy_core(self, x, sigma):
        cache, factor, factor_2 = self._get_factors(sigma)
        x, saved, _ = self._transformation(factor_2 * x, cache)
        energy = (factor * self._potential(x)).sum(dim=(1, 2, 3)) / self.num_features
        x = torch.tanh(x) * factor / self.num_features
        grad = factor_2 * self._transformation_T(x, saved)
        return energy, grad

    def _potential(self, x):
        return F.softplus(2 * x) - x - 0.69314718056  # Hardcode log(2)

    def _transformation(
        self, x, cache, compute_gains=True, compute_curv=False
    ):  # Note: wΨ(Wx)
        x = self.K1(x)  # Note: Wx
        x_list = [x] + [None] * (self.num_scales - 1)

        saved = [None] * self.num_mb
        saved_curv = [None] * self.num_mb
        for i in range(self.num_mb):
            x_list, saved[i], saved_curv[i] = self.mb[i](
                x_list, self.sigma_interpolator, cache, compute_gains, compute_curv
            )

        return x_list[0], saved, saved_curv

    def _transformation_T(self, grad_out, saved, srcs=None, cache_adj=False):
        """Reverse (vector-Jacobian) pass through the transformation. Modes:
        - default: return the input gradient Jᵀ·grad_out.
        - cache_adj=True: also return the per-block adjoint activations for the HVP
          setup; return becomes (grad_in, saved_adj).
        - srcs given: inject the per-block network-curvature source into the reverse
          (the second-order term used by _hvp_apply)."""
        grad_x = [grad_out] + [None] * (self.num_scales - 1)

        saved_adj = [None] * self.num_mb
        for i in range(self.num_mb)[::-1]:
            grad_x, saved_adj[i] = self.mb[i].backward(
                grad_x, saved[i], None if srcs is None else srcs[i], cache_adj
            )

        grad_in = self.K1.backward(grad_x[0])
        return (grad_in, saved_adj) if cache_adj else grad_in

    def _transformation_jvp(self, xdot, saved):
        xdot = self.K1(xdot)
        xdot_list = [xdot] + [None] * (self.num_scales - 1)

        saved_q = [None] * self.num_mb
        for i in range(self.num_mb):
            xdot_list, saved_q[i] = self.mb[i].jvp(xdot_list, saved[i])

        return xdot_list[0], saved_q


def _swish(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sig = torch.sigmoid(x)
    y = x * sig
    y_prime = sig * (1.0 + x - y)
    return y, y_prime


def _swish_backward(
    x: torch.Tensor, grad_y: torch.Tensor, grad_y_prime: torch.Tensor
) -> torch.Tensor:
    sig = torch.sigmoid(x)
    sig_p = sig * (1.0 - sig)
    y_prime = sig + x * sig_p
    y_double_prime = sig_p * (2.0 + x * (1.0 - 2.0 * sig))
    return grad_y * y_prime + grad_y_prime * y_double_prime


def _swish2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sp = torch.sigmoid(x)
    sm = torch.sigmoid(-x)  # == 1 - sp, but cancellation-free
    sig_p = sp * sm
    y = x * sp
    y_prime = sp + x * sig_p
    y_double_prime = sig_p * (2.0 + x * (sm - sp))
    return y, y_prime, y_double_prime


def _mul_nested(a, b):
    # Elementwise product of two gain-shaped caches: a list over macroblocks of
    # (per-scale list, per-scale list) pairs, preserving None entries.
    def mul(xs, ys):
        return [None if x is None else x * y for x, y in zip(xs, ys)]

    return [(mul(aa, ba), mul(ab, bb)) for (aa, ab), (ba, bb) in zip(a, b)]


class Swish_fun2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y, y_prime = _swish(x)
        ctx.save_for_backward(x)
        return y, y_prime

    @staticmethod
    def backward(ctx, grad_y, grad_y_prime):
        x = ctx.saved_tensors[0]
        return _swish_backward(x, grad_y, grad_y_prime)


class Swish2(nn.Module):
    def forward(self, x, with_prime=True):
        if with_prime:
            return Swish_fun2.apply(x)
        return F.silu(x)


class MicroBlock(nn.Module):
    def __init__(self, num_features, normalize_filters=True):
        super().__init__()
        self.num_features = num_features
        self.conv1 = Conv2d(
            num_features,
            num_features,
            kernel_size=3,
            normalize_filters=normalize_filters,
            bias=False,
        )
        self.act = Swish2()
        self.conv2 = Conv2d(
            num_features,
            num_features,
            kernel_size=3,
            normalize_filters=normalize_filters,
            bias=False,
        )
        self.emb_key_a = None
        self.emb_key_b = None

    def forward(
        self, x, sigma_interpolator, cache, compute_gains=True, compute_curv=False
    ):
        s_out = sigma_interpolator.slice_dim(cache, self.emb_key_a).view(
            -1, self.num_features, 1, 1
        )
        s_in = sigma_interpolator.slice_dim(cache, self.emb_key_b).view(
            -1, self.num_features, 1, 1
        )
        h = self.conv1(x) * s_in
        if not compute_gains:
            a_f = self.act(h, with_prime=False)
            return x + self.conv2(s_out * a_f), None, None
        if compute_curv:
            a_f, a_p, a_pp = _swish2(h)
            curv = s_in * s_in * s_out * a_pp
        else:
            a_f, a_p = self.act(h)
            curv = None
        out = x + self.conv2(s_out * a_f)
        gain = s_in * s_out * a_p
        return out, gain, curv

    def jvp(self, xdot, gain):
        q = self.conv1(xdot)
        outdot = xdot + self.conv2(gain * q)
        return outdot, q

    def backward(self, grad_out, gain, src=None):
        adj_act = self.conv2.backward(grad_out)
        grad = gain * adj_act
        if src is not None:  # tangent reverse: add the network-curvature source
            grad = grad + src
        return grad_out + self.conv1.backward(grad), adj_act


class MacroBlock(nn.Module):
    def __init__(
        self,
        num_features,
        num_scales=3,
        multiplier=1,
        normalize_filters=True,
    ):
        super().__init__()
        self.num_scales = num_scales

        self.mb = nn.ModuleList()
        for i in range(num_scales - 1):
            features_i = int(num_features * multiplier**i)
            self.mb.append(
                nn.ModuleList(
                    [
                        MicroBlock(features_i, normalize_filters=normalize_filters),
                        MicroBlock(features_i, normalize_filters=normalize_filters),
                    ]
                )
            )

        # Coarsest scale has only one microblock
        coarsest_features = int(num_features * multiplier ** (num_scales - 1))
        self.mb.append(
            nn.ModuleList(
                [MicroBlock(coarsest_features, normalize_filters=normalize_filters)]
            )
        )

        self.conv_down = nn.ModuleList()
        self.conv_up = nn.ModuleList()
        for i in range(1, num_scales):
            f_in = int(num_features * multiplier ** (i - 1))
            f_out = int(num_features * multiplier**i)
            self.conv_down.append(
                ConvScale2d(f_in, f_out, kernel_size=3, zero_mean=False)
            )
            self.conv_up.append(
                ConvScaleTranspose2d(f_in, f_out, kernel_size=3, zero_mean=False)
            )

    def forward(
        self, x, sigma_interpolator, cache, compute_gains=True, compute_curv=False
    ):
        gains_a = [None] * self.num_scales
        gains_b = [None] * self.num_scales
        curv_a = [None] * self.num_scales
        curv_b = [None] * self.num_scales
        for i in range(self.num_scales):
            x[i], gains_a[i], curv_a[i] = self.mb[i][0](
                x[i], sigma_interpolator, cache, compute_gains, compute_curv
            )
            if i < self.num_scales - 1:
                x_i_down = self.conv_down[i](x[i])
                x[i + 1] = x_i_down if x[i + 1] is None else x[i + 1] + x_i_down

        for i in range(self.num_scales)[::-1]:
            if i < self.num_scales - 1:
                x_ip1_up = self.conv_up[i](x[i + 1], x[i].shape)
                x[i] = x[i] + x_ip1_up
                x[i], gains_b[i], curv_b[i] = self.mb[i][1](
                    x[i], sigma_interpolator, cache, compute_gains, compute_curv
                )

        return x, (gains_a, gains_b), (curv_a, curv_b)

    def backward(self, grad_x, gains, srcs=None, cache_adj=False):
        gains_a, gains_b = gains
        src_a, src_b = srcs if srcs is not None else (None, None)
        adj_a = [None] * self.num_scales
        adj_b = [None] * self.num_scales
        for i in range(self.num_scales):
            if i < self.num_scales - 1:
                grad_x[i], adj = self.mb[i][1].backward(
                    grad_x[i], gains_b[i], None if src_b is None else src_b[i]
                )
                if cache_adj:
                    adj_b[i] = adj
                grad_x_ip1_up = self.conv_up[i].backward(grad_x[i])
                grad_x[i + 1] = (
                    grad_x_ip1_up
                    if grad_x[i + 1] is None
                    else grad_x[i + 1] + grad_x_ip1_up
                )

        for i in range(self.num_scales)[::-1]:
            if i < self.num_scales - 1:
                grad_x_i_down = self.conv_down[i].backward(
                    grad_x[i + 1], grad_x[i].shape
                )
                grad_x[i] = grad_x[i] + grad_x_i_down
            grad_x[i], adj = self.mb[i][0].backward(
                grad_x[i], gains_a[i], None if src_a is None else src_a[i]
            )
            if cache_adj:
                adj_a[i] = adj

        return grad_x, ((adj_a, adj_b) if cache_adj else None)

    def jvp(self, xdot, gains):
        gains_a, gains_b = gains
        q_a = [None] * self.num_scales
        q_b = [None] * self.num_scales
        for i in range(self.num_scales):
            xdot[i], q_a[i] = self.mb[i][0].jvp(xdot[i], gains_a[i])
            if i < self.num_scales - 1:
                xd_down = self.conv_down[i](xdot[i])
                xdot[i + 1] = xd_down if xdot[i + 1] is None else xdot[i + 1] + xd_down

        for i in range(self.num_scales)[::-1]:
            if i < self.num_scales - 1:
                xd_up = self.conv_up[i](xdot[i + 1], xdot[i].shape)
                xdot[i] = xdot[i] + xd_up
                xdot[i], q_b[i] = self.mb[i][1].jvp(xdot[i], gains_b[i])

        return xdot, (q_a, q_b)


class MLPSigmaConditioner(nn.Module):
    """
    Learned per-dimension constant (base) plus MLP correction in log-sigma space.
    Sigma is encoded via sinusoidal Fourier features (0.5–3 cycles over [sigma_min, sigma_max])
    before the MLP. Initialized as a pure constant.
    """

    INV_LOG_2 = 1.4426950408889634

    def __init__(self):
        super().__init__()
        self._registry: dict[str, tuple[int, int]] = {}
        self._inits: dict[str, float] = {}
        self._total_dim = 0
        self.base: nn.Parameter | None = None
        self.delta_net: nn.Sequential | None = None

    def register(self, name: str, dim: int, init: float = 0.0):
        assert self.base is None, "Cannot register after build()"
        self._registry[name] = (self._total_dim, self._total_dim + dim)
        self._inits[name] = init
        self._total_dim += dim

    def build(
        self,
        hidden: int = 128,
        n_freq: int = 8,
        sigma_min: float = 1.0,
        sigma_max: float = 30.0,
    ):
        base_init = torch.zeros(self._total_dim)
        for name, (s, e) in self._registry.items():
            base_init[s:e] = self._inits[name]
        self.base = nn.Parameter(base_init)
        log_range = math.log(sigma_max / sigma_min)
        self.register_buffer(
            "freqs",
            torch.linspace(0.5, 3.0, n_freq) * 2 * math.pi / log_range,
            persistent=False,
        )
        self.delta_net = nn.Sequential(
            nn.Linear(2 * n_freq, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self._total_dim),
        )
        nn.init.zeros_(self.delta_net[-1].bias)
        nn.init.normal_(self.delta_net[-1].weight, std=0.01)
        # fixed log-sigma grid for the curvature penalty (not part of state_dict)
        self.register_buffer(
            "curv_log_sigma",
            torch.linspace(math.log(sigma_min), math.log(sigma_max), 128),
            persistent=False,
        )

    def forward(self, sigma):
        sigma = (
            torch.as_tensor(sigma)
            .reshape(-1)
            .to(dtype=self.base.dtype, device=self.base.device)
        )
        log_s = torch.log(sigma.clamp(min=1e-6)).unsqueeze(-1)  # [B, 1]
        ff = torch.cat(
            [torch.sin(log_s * self.freqs), torch.cos(log_s * self.freqs)], dim=-1
        )
        raw = self.base.unsqueeze(0) + self.delta_net(ff)  # [B, total_dim]
        return F.softplus(raw) * self.INV_LOG_2

    def slice_dim(self, cache: torch.Tensor, name: str) -> torch.Tensor:
        s, e = self._registry[name]
        return cache[:, s:e]

    def curvature_penalty(self) -> torch.Tensor:
        """Mean squared second derivative of the hidden trunk features w.r.t.
        log-sigma (H^2 norm), via finite differences on a fixed log-spaced grid
        over the conditioner's [sigma_min, sigma_max] range."""
        log_s = self.curv_log_sigma  # [n], evenly spaced in log-sigma
        step = log_s[1] - log_s[0]
        ff = torch.cat(
            [
                torch.sin(log_s[:, None] * self.freqs),
                torch.cos(log_s[:, None] * self.freqs),
            ],
            dim=-1,
        )
        feats = self.delta_net[:-1](ff)  # [n, hidden], Fourier readin + SiLU
        d2 = (feats[2:] - 2 * feats[1:-1] + feats[:-2]) / step**2
        return d2.square().mean()
