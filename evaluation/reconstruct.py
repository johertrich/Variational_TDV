"""Shared variational reconstruction and gradients through converged solutions."""

import copy
import inspect

import torch
from deepinv.optim import L2
from deepinv.optim.utils import minres
from deepinv.physics import LinearPhysics
from torch.nn.utils import parametrize

from . import lbfgs, nmAPG, panoc


_SOLVERS = {"lbfgs": lbfgs.solve, "nmapg": nmAPG.solve, "panoc": panoc.solve,
            "panoc_lite": panoc.solve_lite}


def batch_subset(physics, inds, batch):
    """``physics`` restricted to the samples ``inds`` when its mask, filter or filter phase holds one entry per sample."""
    buffers = getattr(physics, "_buffers", {})
    per_sample = {
        k: buffers[k][inds]
        for k in ("mask", "filter", "angle")
        if torch.is_tensor(buffers.get(k)) and batch > 1 and buffers[k].dim() > 0
        and buffers[k].shape[0] == batch
    }
    if not per_sample or len(inds) == batch:
        return physics
    subset = copy.copy(physics)
    subset._buffers = {**buffers, **per_sample}
    return subset


class Reconstructor:
    """Variational reconstruction x = argmin_x D(x, y) + lmbd R(x, sigma) with exposed parameters.

    ``solve`` returns the minimizer and solver statistics under ``torch.no_grad``; with a proximal
    data-fidelity step the initial step size is 1 / lmbd. ``denoise`` is the optional
    final step x - grad R(x, sigma_den), the identity when ``sigma_den`` is None, and
    stays differentiable in x and in the regularizer parameters. Calling the reconstructor
    returns the denoised minimizer and statistics. ``attach`` returns the output
    at a given solution as a differentiable function of the regularizer parameters.

    ``tol`` controls the nmAPG step tolerance, the PANOC relative residual tolerance,
    or the L-BFGS scaled gradient tolerance. ``solver_options`` go to the selected
    solver unchanged. PANOC and PANOC-lite require ``prox_data_fidelity=True``; L-BFGS forbids it.
    ``sigma``, ``lmbd`` and ``sigma_den`` are scalars or per-sample tensors (one value per image).
    Set solver_options={"track_history": True} to include stats["history"].
    Each entry records the iteration number, elapsed seconds, active sample indices,
    and the objective and stopping criterion per active sample before final denoising.
    """

    def __init__(
        self,
        regularizer,
        data_fidelity,
        sigma,
        lmbd,
        sigma_den=None,
        method="lbfgs",
        prox_data_fidelity=False,
        max_iter=1000,
        tol=1e-6,
        step_size=1e-1,
        solver_options=None,
    ):
        self.regularizer = regularizer
        self.data_fidelity = data_fidelity
        self.sigma = sigma
        self.lmbd = lmbd
        self.sigma_den = sigma_den
        self.method = method
        self.prox_data_fidelity = prox_data_fidelity
        self.max_iter = max_iter
        self.tol = tol
        self.step_size = step_size
        self.solver_options = dict(solver_options or {})

    def sigma_like(self, x, sigma=None):
        """Per-sample noise level for the batch x (``self.sigma`` by default); also used for ``lmbd``."""
        sigma = self.sigma if sigma is None else sigma
        return (
            torch.as_tensor(sigma, dtype=x.dtype, device=x.device)
            .reshape(-1)
            .expand(x.shape[0])
        )

    def _objective(self, y, physics, x_init):
        """Build the smooth objective and optional proximal data term for this batch."""
        x = x_init.detach().clone() if x_init is not None else physics.A_dagger(y)
        sigma = self.sigma_like(y)
        lmbd = self.sigma_like(y, self.lmbd).detach()
        scale = lambda v, inds: lmbd[inds].reshape(-1, *([1] * (v.ndim - 1))) * v
        has_energy = "get_energy" in inspect.signature(self.regularizer.grad).parameters
        physics_at = lambda inds: batch_subset(physics, inds, len(y))

        def f(x, inds):
            value = scale(self.regularizer(x, sigma=sigma[inds]).detach(), inds)
            if not self.prox_data_fidelity:
                value = self.data_fidelity(x, y[inds], physics_at(inds)).detach() + value
            return value

        def nabla_f(x, inds):
            grad = scale(self.regularizer.grad(x, sigma=sigma[inds]).detach(), inds)
            if not self.prox_data_fidelity:
                grad = self.data_fidelity.grad(x, y[inds], physics_at(inds)).detach() + grad
            return grad

        def f_and_nabla(x, inds):
            if not has_energy:
                return f(x, inds).reshape(-1), nabla_f(x, inds)
            value, grad = self.regularizer.grad(x, get_energy=True, sigma=sigma[inds])
            value, grad = scale(value.detach(), inds), scale(grad.detach(), inds)
            if not self.prox_data_fidelity:
                value = self.data_fidelity(x, y[inds], physics_at(inds)).detach() + value
                grad = self.data_fidelity.grad(x, y[inds], physics_at(inds)).detach() + grad
            return value.reshape(-1), grad

        g = prox_g = None
        if self.prox_data_fidelity:
            g = lambda x, inds: self.data_fidelity(x, y[inds], physics_at(inds)).detach()
            prox_g = lambda x, inds, gamma: self.data_fidelity.prox(
                x, y[inds], physics_at(inds), gamma=gamma
            ).detach()
        return dict(
            x=x, f=f, nabla_f=nabla_f, f_and_nabla=f_and_nabla, g=g, prox_g=prox_g
        )

    @torch.no_grad()
    def solve(self, y, physics, x_init=None):
        """Return the raw minimizer and statistics; no final denoising or solve gradients."""
        solver = _SOLVERS[self.method]
        lmbd = self.sigma_like(y, self.lmbd).detach().double()
        objective = self._objective(y, physics, x_init)
        with parametrize.cached():
            return solver(
                objective,
                step_size=1 / lmbd if self.prox_data_fidelity else self.step_size,
                max_iter=self.max_iter,
                tol=self.tol,
                **self.solver_options,
            )

    def denoise(self, x, sigma_den=None):
        sigma_den = self.sigma_den if sigma_den is None else sigma_den
        if sigma_den is None:
            return x
        return x - self.regularizer.grad(x, sigma=self.sigma_like(x, sigma_den))

    def __call__(self, y, physics, x_init=None):
        x, stats = self.solve(y, physics, x_init)
        return self.denoise(x), stats

    def attach(
        self,
        x_star,
        y,
        physics,
        grad="jfb",
        minres_tol=1e-5,
        minres_max_iter=1000,
        minres_damping=1e-5,
        jfb_step_size=None,
        stats=None,
    ):
        """``denoise`` of the (detached) solution x_star, differentiable in the regularizer parameters.

        ``jfb``: x_star, differentiable as one step of the solver's fixed-point map at x_star
        (forward-backward with the proximal data step, gradient step otherwise); the Jacobian of the
        solve is dropped, and the value stays x_star, so a loss sees the actual reconstruction.
        With nmAPG ``stats``, the backward step uses per-sample 1/L (lmbd/L for a
        proximal data step). Otherwise it defaults to ``self.step_size``, or 1 for
        a proximal data step. ``jfb_step_size`` explicitly overrides this scale;
        the proximal parameter is step / lmbd. Scalars and per-sample tensors are accepted.
        ``ift``: x_star, differentiable as the gradient step x - grad F(x), F = D + lmbd R, with a
        backward hook that replaces the incoming gradient g by
        (Hess F(x*) + minres_damping I)^{-1} g (MINRES); autograd then yields the damped implicit
        gradient, and the final denoising step enters by the chain rule. Damping affects only
        the backward solve; set it to zero for the undamped implicit gradient. With PANOC-lite
        ``stats``, MINRES starts at the SHINE estimate and uses the data-prox Jacobian
        P = (I + gamma Hess D)^-1 as a positive-definite preconditioner.
        ``shine``: approximate the undamped implicit gradient by sharing the final L-BFGS
        inverse H (Ramzi et al., https://arxiv.org/abs/2106.00553). The normal-map Jacobian
        is Hess F P, so the adjoint applies H^T P to the incoming gradient. L-BFGS H is
        symmetric. Requires PANOC-lite ``stats``; MINRES options apply only to ``ift``.
        Both implicit modes require linear physics and quadratic L2 data fidelity.
        """
        grad = grad.lower()
        x = x_star.detach()
        sigma = self.sigma_like(x)
        lmbd = self.sigma_like(x, self.lmbd).reshape(-1, *([1] * (x.ndim - 1)))
        if grad == "jfb":
            step = jfb_step_size
            if step is None:
                step = 1.0 if self.prox_data_fidelity else self.step_size
                if self.method == "nmapg" and stats is not None:
                    step = (lmbd if self.prox_data_fidelity else 1.0) / stats["L"]
            step = torch.as_tensor(step, dtype=x.dtype, device=x.device).detach()
            if step.ndim == 1:
                step = step.reshape(-1, *([1] * (x.ndim - 1)))
            if self.prox_data_fidelity:
                z = x - step * self.regularizer.grad(x, sigma=sigma)
                z = self.data_fidelity.prox(z, y, physics, gamma=step / lmbd)
            else:
                z = x - step * (
                    self.data_fidelity.grad(x, y, physics)
                    + lmbd * self.regularizer.grad(x, sigma=sigma)
                )
            return self.denoise(x + (z - z.detach()))
        if grad not in ("ift", "shine"):
            raise ValueError(f"unknown gradient {grad!r}; use 'jfb', 'ift' or 'shine'")
        if not isinstance(physics, LinearPhysics) or not isinstance(self.data_fidelity, L2):
            raise ValueError("Implicit gradients require linear physics and quadratic L2 data fidelity")
        memory = self.prox_data_fidelity and stats is not None and "hessians" in stats
        if grad == "shine" and not memory:
            raise ValueError("SHINE needs the stats of a PANOC-lite solve")
        if memory:
            if "gamma" not in stats or len(stats["hessians"]) != len(x):
                raise ValueError("PANOC-lite stats need one L-BFGS estimate per sample and final gamma")
            gamma = self.sigma_like(x, stats["gamma"]).detach().reshape(-1, *([1] * (x.ndim - 1)))
            if not bool((torch.isfinite(gamma) & (gamma > 0)).all()):
                raise ValueError("PANOC-lite gamma must be finite and positive")
        grad_f = self.data_fidelity.grad(x, y, physics) + lmbd * self.regularizer.grad(x, sigma=sigma)
        z = x - (grad_f - grad_f.detach())
        if z.requires_grad:
            ctx = [None]

            def hessian(v):
                with torch.no_grad():
                    reg_hv, ctx[0] = self.regularizer.hvp(x, sigma, v, ctx=ctx[0])
                    data_hv = self.data_fidelity.norm * physics.A_adjoint(physics.A(v))
                    return data_hv + lmbd.detach() * reg_hv + minres_damping * v

            if memory:
                zero_y = torch.zeros_like(y)

                def metric(v):
                    # Zero observations give the linear part directly, without affine cancellation.
                    return self.data_fidelity.prox(v, zero_y, physics, gamma=gamma)

                def shine(g):
                    pg = metric(g)
                    return torch.stack([-h.solve(v.flatten()) for h, v in zip(stats["hessians"], pg)]).view_as(g)

            def implicit(g):
                with torch.no_grad(), parametrize.cached():
                    if grad == "shine":
                        q = shine(g)
                    elif memory:
                        q = minres(hessian, g, init=shine(g), precon=metric,
                                   max_iter=minres_max_iter, tol=minres_tol)
                    else:
                        q = minres(hessian, g, max_iter=minres_max_iter, tol=minres_tol)
                if not bool(torch.isfinite(q).all()):
                    raise FloatingPointError(
                        f"non-finite {grad.upper()} implicit-gradient estimate"
                    )
                return q

            z.register_hook(implicit)
        return self.denoise(z)