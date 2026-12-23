import torch
import numpy as np
from typing import Callable
import warnings

from ._history import IterationHistory


# Implements Algorithm 4 from the supplementary material of
#
# Huan Li, Zhouchen Lin
# Accelerated Proximal Gradient Methods for Nonconvex Programming
# NeurIPS 2015
#
# [1] https://papers.nips.cc/paper_files/paper/2015/hash/f7664060cc52bc6f3d620bcedc94a4b6-Abstract.html
# [2] https://papers.nips.cc/paper_files/paper/2015/file/f7664060cc52bc6f3d620bcedc94a4b6-Supplemental.zip


def nonmonotone_accelerated_proximal_gradient(
    x0: torch.Tensor,
    f: Callable,
    nabla_f: Callable = None,
    f_and_nabla: Callable = None,
    g: Callable = None,
    prox_g: Callable = None,
    weighting: float = 1.0,  # minimize f + weighting*g
    max_iter: int = 2000,
    L_init: float = 1.0,
    tol: float = 1e-4,
    rho: float = 0.5,
    delta: float = 0.1,
    eta: float = 0.8,
    verbose: bool = False,
    callback=None,
):
    """Minimize independent batch objectives ``f(x) + weighting * g(x)`` with nmAPG.

    Objective and gradient callables take ``(x, inds)``, where ``inds`` selects
    the active batch samples. ``prox_g(x, inds, gamma)`` applies the proximal
    step. With ``g=None``, the proximal step is the identity.

    ``f_and_nabla`` can compute the value and gradient together. Otherwise
    ``f`` and ``nabla_f`` are evaluated separately, with an autograd fallback
    when no gradient is supplied.

    The method combines acceleration, Barzilai-Borwein step sizes, and
    nonmonotone backtracking (Algorithm 4 of Li and Lin, 2015).
    ``tol`` bounds the relative change between successive iterates.
    This numerical solve does not support differentiation through its iterates.

    Returns the minimizer, per-sample Lipschitz estimates, iteration counts,
    line-search counts, and convergence flags.
    """
    if f_and_nabla is None:
        if nabla_f is None:

            def f_and_nabla(x, inds):
                with torch.enable_grad():
                    x_ = x.clone()
                    x_.requires_grad_(True)
                    vals = f(x_, inds)
                    z = torch.sum(vals)
                    grad = torch.autograd.grad(z, x_)[0]
                return vals.detach(), grad.detach()

        else:
            f_and_nabla = lambda x, inds: (f(x, inds), nabla_f(x, inds))
    if nabla_f is None:
        nabla_f = lambda x, inds: f_and_nabla(x, inds)[1]
    if g is None:
        g = lambda x, inds: 0
        prox_g = lambda x, inds, param: x
    elif prox_g is None:
        raise ValueError("If g is used, prox_g has to be defined (given: prox_g=None)!")

    # initialize variables
    x0 = x0.detach()
    x = x0.clone()  # Noation of the paper: x1
    x_old = x.clone()  # x0
    z = x0.clone()  # z1
    t = 1.0  # t1
    t_old = 0.0  # t0
    q = 1.0  # q1
    idx = torch.arange(0, x.shape[0], device=x.device)
    c = f(x, idx) + weighting * g(x, idx)  # c1
    L = torch.as_tensor(L_init, dtype=x.dtype, device=x.device).reshape(-1).expand(x.shape[0]).clone()
    while len(L.shape) < len(x0.shape):
        L = L.unsqueeze(-1)
    res = (tol + 1) * torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
    grad_f = torch.zeros_like(x)  # nabla F(x)
    x_bar = torch.zeros_like(x)
    x_bar_old = x_bar.clone()
    grad_f_old = grad_f.clone()

    iterations = torch.zeros((x.shape[0],), dtype=torch.int, device=x.device)
    line_searches = torch.zeros((x.shape[0],), dtype=torch.int, device=x.device)
    n_dims = len(x0.shape) - 1
    # backtrack until the step has shrunk below machine precision, i.e. L grows <= 1/eps
    max_line_searches = int(np.ceil(np.log(1 / torch.finfo(x.dtype).eps) / np.log(1 / rho)))

    # Main loop
    for i in range(max_iter):
        iterations[idx] += 1
        assert not torch.any(
            torch.isnan(x)
        ), "Numerical errors! Some values became NaN!"
        x_bar[idx] = (
            x[idx]
            + t_old / t * (z[idx] - x[idx])
            + (t_old - 1) / t * (x[idx] - x_old[idx])
        )  # Eq 148, x_bar = yk
        x_old.copy_(x)
        energy_f, grad_f[idx] = f_and_nabla(x_bar[idx], idx)
        energy_g = g(x_bar[idx], idx)
        energy = energy_f + weighting * energy_g

        # Lipschitz Update (Barzilai-Borwein style step)
        if i > 0:
            dx = grad_f[idx] - grad_f_old[idx]  # r in the paper
            s = (dx * dx).sum(list(range(1, len(x0.shape))), keepdim=True)  # r^Tr
            L[idx] = torch.clip(
                s
                / (dx * (x_bar[idx] - x_bar_old[idx]))
                .sum(list(range(1, len(x0.shape))), keepdim=True)
                .abs()
                .clip(min=1e-12, max=None),  # alpha_y = <s,r>/<r,r> in paper, Eq 150
                min=1e-12,
                max=None,
            )  # clips for stability
        # line search on z (Eq 151 and 152)
        idx_search = idx
        idx_sub = torch.arange(0, idx.shape[0], device=x.device)
        energy_new = energy.clone()
        dx = z[idx] - x_bar[idx]

        for ii in range(max_line_searches):
            z[idx_search] = prox_g(
                x_bar[idx_search] - grad_f[idx_search] / L[idx_search],
                idx_search,
                weighting / L[idx_search],
            )  # Eq 151, 1/L = alpha_y
            dx[idx_sub] = z[idx_search] - x_bar[idx_search]
            bound = torch.max(
                energy[idx_sub].view([-1] + n_dims * [1]),
                c[idx_search].view([-1] + n_dims * [1]),
            ) - delta * (dx[idx_sub] * dx[idx_sub]).sum(
                list(range(1, len(x0.shape))), keepdim=True
            )

            energy_new_ = f(z[idx_search], idx_search) + weighting * g(
                z[idx_search], idx_search
            )
            if torch.all(energy_new_ <= bound.view(-1)):
                energy_new[idx_sub] = energy_new_
                break
            energy_new[idx_sub] = energy_new_
            idx_sub = idx_sub[~(energy_new_ <= bound.view(-1))]
            idx_search = idx[idx_sub]
            L[idx_search] = L[idx_search] / rho
            line_searches[idx_search] += 1
        # If for Eq 153-158 of the paper
        idx2 = (
            (
                energy_new[:]
                >= (c[idx] - delta * (dx * dx).sum(list(range(1, len(x0.shape)))))
            )
            .nonzero()
            .view(-1)
        )
        if idx2.nelement() > 0:
            idx_idx2 = idx[idx2]
            grad_fx = nabla_f(x[idx_idx2], idx_idx2)  # nabla f(xk)

            if i > 0:
                dx = grad_fx - grad_f_old[idx_idx2]
                s = (dx * dx).sum(list(range(1, len(x0.shape))), keepdim=True)
                L[idx_idx2] = torch.clip(
                    s
                    / (dx * (x[idx_idx2] - x_bar_old[idx_idx2]))
                    .sum(list(range(1, len(x0.shape))), keepdim=True)
                    .abs()
                    .clip(min=1e-12, max=None),
                    min=1e-12,
                    max=None,
                )

            # Line search on v
            for ii in range(max_line_searches):
                v = prox_g(
                    x[idx_idx2] - grad_fx / L[idx_idx2],
                    idx_idx2,
                    weighting / L[idx_idx2],
                )
                dx = v - x[idx_idx2]
                bound = c[idx_idx2].view([-1] + n_dims * [1]) - delta * (dx * dx).sum(
                    list(range(1, len(x0.shape))), keepdim=True
                )
                energy_new2 = f(v, idx_idx2) + weighting * g(v, idx_idx2)
                if torch.all(energy_new2 <= bound.view(-1) * (1 + 1e-4)):
                    break
                L[idx_idx2] = torch.where(
                    energy_new2.view([-1] + n_dims * [1]) <= bound,
                    L[idx_idx2],
                    L[idx_idx2] / rho,
                )
                line_searches[idx_idx2] += 1
            x[idx] = z[idx]
            idx3 = (energy_new2 <= energy_new[idx2]).nonzero().view(-1)
            tmp = idx_idx2[idx3]
            x[tmp] = v[idx3]
            f_plus_g_x = energy_new
            idx2_idx3 = idx2[idx3]
            f_plus_g_x[idx2_idx3] = energy_new2[idx3]
        else:
            x[idx] = z[idx]
            f_plus_g_x = energy_new
        t_old = t
        t = (np.sqrt(4.0 * t_old**2 + 1.0) + 1.0) / 2.0  # Eq 159 of the paper
        q_old = q
        q = eta * q + 1.0  # Eq 160 of the paper
        c[idx] = (eta * q_old * c[idx] + f_plus_g_x) / q  # Eq 161 of the paper
        denominator = torch.linalg.vector_norm(
            x[idx], ord=2, dim=list(range(1, len(x0.shape)))
        ).clamp_min(torch.finfo(x.dtype).eps)
        res[idx] = torch.linalg.vector_norm(
            x[idx] - x_old[idx], ord=2, dim=list(range(1, len(x0.shape)))
        ) / denominator
        assert not torch.any(
            torch.isnan(res)
        ), "Numerical errors! Some values became NaN!"
        if callback is not None:
            callback(idx, f_plus_g_x, res[idx])
        condition = res >= tol
        idx = condition.nonzero().view(-1)  # Update which data to still iterate on

        if torch.max(res) < tol:
            if verbose:
                print(f"Converged in iter {i}, tol {torch.max(res).item():.6f}")
            break
        x_bar_old.copy_(x_bar)
        grad_f_old.copy_(grad_f)
    if verbose and (torch.max(res) >= tol):
        warnings.warn(f"max iter reached, tol {torch.max(res).item():.6f}")
    converged = res < tol
    return x, L, iterations, line_searches, converged


def solve(objective, *, step_size, max_iter, tol, track_history=False, **options):
    """Solve a reconstruction objective and return its minimizer and statistics."""
    history = IterationHistory(objective["x"]) if track_history else None
    rec, L, steps, line_searches, converged = nonmonotone_accelerated_proximal_gradient(
        objective["x"], objective["f"],
        nabla_f=objective["nabla_f"],
        f_and_nabla=objective["f_and_nabla"],
        g=objective["g"], prox_g=objective["prox_g"],
        weighting=1.0, max_iter=max_iter, L_init=1 / step_size, tol=tol,
        callback=history, **options,
    )
    stats = dict(
        steps=steps.max().item(), steps_all=steps, converged=converged,
        L=L.detach(), line_searches_all=line_searches,
    )
    if history is not None:
        stats["history"] = history.stats()
    return rec, stats