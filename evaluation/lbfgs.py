# Derived from pytorch-minimize (MIT, (c) 2021 Reuben Feinman); see LICENSE.
# _cubic_interpolate_batch is ported from:
#   https://github.com/torch/optim/blob/master/polyinterp.lua
#   Copyright (c) 2016 Facebook, Inc. (BSD license)
from collections import deque
import torch

from ._history import IterationHistory


class _LBFGSHessian:
    def __init__(self, history_size=10, min_curvature=0.0):
        self.history = deque(maxlen=history_size)
        self.H_diag = 1.0
        self.min_curvature = min_curvature

    def solve(self, grad):
        d = grad.neg()
        alphas = []
        for s_i, y_i, rho_i in reversed(self.history):
            a = rho_i * s_i.dot(d)
            alphas.append(a)
            d.addcmul_(y_i, a, value=-1)
        d.mul_(self.H_diag)
        for (s_i, y_i, rho_i), a in zip(self.history, reversed(alphas)):
            beta_i = rho_i * y_i.dot(d)
            d.addcmul_(s_i, a - beta_i)
        return d

    def update(self, s, y):
        """Store ``s = x[k+1] - x[k]`` and ``y = grad[k+1] - grad[k]``
        when the pair has sufficient positive curvature
        (``s^T y > 1e-10`` and ``s^T y >= min_curvature ||s||^2``).
        """
        rho_inv = y.dot(s)
        if rho_inv <= 1e-10 or rho_inv < self.min_curvature * s.dot(s):
            return
        self.history.append((s, y, 1.0 / rho_inv))
        self.H_diag = rho_inv / y.dot(y)


def _cubic_interpolate_batch(x1, f1, g1, x2, f2, g2, xmin_bound=None, xmax_bound=None):
    if xmin_bound is None:
        xmin_bound = torch.minimum(x1, x2)
    if xmax_bound is None:
        xmax_bound = torch.maximum(x1, x2)
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1 ** 2 - g1 * g2
    d2 = d2_square.clamp(min=0, max=None).sqrt()
    min_pos = x2.clone()
    inds = x1 <= x2
    other = torch.logical_not(inds)
    min_pos[inds] = x2[inds] - (x2[inds] - x1[inds]) * (
        (g2[inds] + d2[inds] - d1[inds]) / (g2[inds] - g1[inds] + 2 * d2[inds])
    )
    min_pos[other] = x1[other] - (x1[other] - x2[other]) * (
        (g1[other] + d2[other] - d1[other]) / (g1[other] - g2[other] + 2 * d2[other])
    )
    out = torch.maximum(min_pos, xmin_bound)
    out = torch.minimum(out, xmax_bound)
    inds = d2_square < 0
    out[inds] = (xmin_bound[inds] + xmax_bound[inds]) / 2.0
    return out


@torch.no_grad()
def lbfgs_semibatched(
    fun_and_grad,
    x0,
    lr=1.0,
    history_size=10,
    max_iter=500,
    tol=1e-6,
    gtd_tol=1e-10,
    verbose=False,
    c1=1e-4,
    c2=0.9,
    tolerance_change=1e-6,
    max_ls=25,
    return_stats=False,
    eta=0.85,
    callback=None,
):
    """Minimize independent batch objectives with a semi-batched L-BFGS solve.

    ``converged`` requires the scaled gradient to reach ``tol``. A solve stops unconverged after ``max_iter`` iterations or when the
    steepest-descent direction is numerically flat (``stalled_all``). ``return_stats``
    adds the per-sample convergence and residual diagnostics to the return value.
    """
    if min(tol, tolerance_change) < 0:
        raise ValueError("L-BFGS tolerances must be non-negative")

    active_inds = torch.arange(x0.shape[0], dtype=torch.int, device=x0.device)
    x_shape = x0.shape[1:]
    f, g = fun_and_grad(x0, active_inds)
    out = torch.zeros_like(x0)
    x = x0.clone().flatten(1, -1)
    g = g.flatten(1, -1)
    f = f.view(-1)
    C = f.clone()
    Q = torch.ones_like(f)
    # Use absolute scaling when the initial gradient norm is below one.
    g_scale = g.norm(dim=-1).clamp(min=1.0)
    hess = [_LBFGSHessian(history_size) for _ in range(x0.shape[0])]
    d = -g
    t = (1.0 / g.abs().sum(-1)).clamp(min=None, max=1) * lr
    n_iters = torch.zeros((x0.shape[0],), dtype=torch.int, device=x0.device)
    stationarity = torch.full(
        (x0.shape[0],), float("inf"), dtype=x0.dtype, device=x0.device
    )
    converged = torch.zeros((x0.shape[0],), dtype=torch.bool, device=x0.device)
    stalled = torch.zeros_like(converged)

    residual = g.norm(dim=-1) / g_scale
    stationarity.copy_(residual)
    initially_converged = residual <= tol
    if torch.any(initially_converged):
        converged[initially_converged] = True
        out[initially_converged] = x[initially_converged].view(-1, *x_shape)
        remaining = torch.logical_not(initially_converged)
        active_inds = active_inds[remaining]
        f = f[remaining]
        x = x[remaining]
        g = g[remaining]
        t = t[remaining]
        d = d[remaining]

    for n_iter in range(1, max_iter + 1):
        if len(active_inds) == 0:
            break

        # --- Quasi-Newton direction ---
        if n_iter > 1:
            d = torch.zeros_like(x)
            for i, ind in enumerate(active_inds):
                d[i] = hess[ind].solve(g[i])

        gtd = torch.sum(g * d, -1)
        non_descent = gtd >= -gtd_tol
        for i in torch.nonzero(non_descent).flatten().tolist():
            hess[active_inds[i]] = _LBFGSHessian(history_size)
        d[non_descent] = -g[non_descent]
        gtd[non_descent] = -torch.sum(g[non_descent].square(), dim=-1)

        # A numerically flat steepest-descent direction terminates as stalled.
        flat_direction = gtd >= -gtd_tol
        if torch.any(flat_direction):
            flat_inds = active_inds[flat_direction]
            stalled[flat_inds] = True
            out[flat_inds] = x[flat_direction].view(-1, *x_shape)

            remaining = torch.logical_not(flat_direction)
            active_inds = active_inds[remaining]
            if len(active_inds) == 0:
                break
            f = f[remaining]
            x = x[remaining]
            g = g[remaining]
            d = d[remaining]
            t = t[remaining]
            gtd = gtd[remaining]

        # Strong Wolfe line search.

        f_ref = C[active_inds]
        d_norm = d.abs().max(-1)[0]
        f_new, g_new = fun_and_grad(
            (x + t[:, None] * d).reshape(-1, *x_shape), active_inds
        )
        n_iters[active_inds] = n_iters[active_inds] + 1
        f_new = f_new.view(-1)
        g_new = g_new.flatten(1, -1)
        gtd_new = torch.sum(g_new * d, -1)
        prev_t, prev_f, prev_g, prev_gtd = (
            torch.zeros((x.shape[0],), dtype=x.dtype, device=x0.device),
            f.clone(),
            g.clone(),
            gtd.clone(),
        )
        curr_t, curr_f, curr_g, curr_gtd = t, f_new, g_new, gtd_new
        done_inds = torch.zeros_like(active_inds).to(torch.bool)
        ls_remaining = torch.arange(len(active_inds), dtype=torch.int, device=x.device)
        lo_t, lo_f, lo_g, lo_gtd = (
            torch.zeros_like(prev_t),
            torch.zeros_like(prev_f),
            torch.zeros_like(prev_g),
            torch.zeros_like(prev_gtd),
        )
        hi_t, hi_f, hi_gtd = (
            torch.zeros_like(prev_t),
            torch.zeros_like(prev_f),
            torch.zeros_like(prev_gtd),
        )

        def bracket(ls_inds):
            fle = prev_f[ls_inds] <= curr_f[ls_inds]
            ls_inds1 = ls_inds[fle]
            ls_inds2 = ls_inds[torch.logical_not(fle)]
            lo_t[ls_inds1], lo_f[ls_inds1], lo_g[ls_inds1], lo_gtd[ls_inds1] = (
                prev_t[ls_inds1],
                prev_f[ls_inds1],
                prev_g[ls_inds1],
                prev_gtd[ls_inds1],
            )
            hi_t[ls_inds1], hi_f[ls_inds1], hi_gtd[ls_inds1] = (
                curr_t[ls_inds1],
                curr_f[ls_inds1],
                curr_gtd[ls_inds1],
            )
            lo_t[ls_inds2], lo_f[ls_inds2], lo_g[ls_inds2], lo_gtd[ls_inds2] = (
                curr_t[ls_inds2],
                curr_f[ls_inds2],
                curr_g[ls_inds2],
                curr_gtd[ls_inds2],
            )
            hi_t[ls_inds2], hi_f[ls_inds2], hi_gtd[ls_inds2] = (
                prev_t[ls_inds2],
                prev_f[ls_inds2],
                prev_gtd[ls_inds2],
            )

        ls_iter = 0
        while ls_iter < max_ls:
            # Bracket an acceptable step.
            inds = (
                curr_f[ls_remaining]
                > f_ref[ls_remaining] + c1 * curr_t[ls_remaining] * gtd[ls_remaining]
            )
            if ls_iter > 1:
                inds2 = curr_f[ls_remaining] >= prev_f[ls_remaining]
                inds = torch.logical_or(inds, inds2)
            ls_inds = ls_remaining[inds]
            bracket(ls_inds)
            ls_remaining = ls_remaining[torch.logical_not(inds)]
            if len(ls_remaining) == 0:
                break
            # Wolfe curvature condition.
            inds = torch.abs(curr_gtd[ls_remaining]) <= -c2 * gtd[ls_remaining]
            ls_inds = ls_remaining[inds]
            lo_t[ls_inds], lo_f[ls_inds], lo_g[ls_inds], lo_gtd[ls_inds] = (
                curr_t[ls_inds],
                curr_f[ls_inds],
                curr_g[ls_inds],
                curr_gtd[ls_inds],
            )
            done_inds[ls_inds] = True
            ls_remaining = ls_remaining[torch.logical_not(inds)]
            if len(ls_remaining) == 0:
                break

            # Bracket when the slope changes sign.
            inds = curr_gtd[ls_remaining] >= 0
            ls_inds = ls_remaining[inds]
            bracket(ls_inds)
            ls_remaining = ls_remaining[torch.logical_not(inds)]
            if len(ls_remaining) == 0:
                break

            min_step = curr_t[ls_remaining] + 0.01 * (
                curr_t[ls_remaining] - prev_t[ls_remaining]
            )
            max_step = curr_t[ls_remaining] * 10
            t = _cubic_interpolate_batch(
                prev_t[ls_remaining],
                prev_f[ls_remaining],
                prev_gtd[ls_remaining],
                curr_t[ls_remaining],
                curr_f[ls_remaining],
                curr_gtd[ls_remaining],
                min_step,
                max_step,
            )
            prev_t.copy_(curr_t)
            prev_f.copy_(curr_f)
            prev_g.copy_(curr_g)
            prev_gtd.copy_(curr_gtd)
            inds = active_inds[ls_remaining]
            f_new, g_new = fun_and_grad(
                (x[ls_remaining] + t[:, None] * d[ls_remaining]).reshape(-1, *x_shape),
                inds,
            )
            f_new = f_new.view(-1)
            g_new = g_new.flatten(1, -1)
            curr_t[ls_remaining] = t.clone()
            curr_f[ls_remaining] = f_new.clone()
            curr_g[ls_remaining] = g_new.clone()
            curr_gtd[ls_remaining] = torch.sum(g_new * d[ls_remaining], -1)
            ls_iter += 1

        fle = f[ls_remaining] <= curr_f[ls_remaining]
        ls_inds1 = ls_remaining[fle]
        ls_inds2 = ls_remaining[torch.logical_not(fle)]
        lo_t[ls_inds1], lo_f[ls_inds1], lo_g[ls_inds1], lo_gtd[ls_inds1] = (
            0,
            f[ls_inds1],
            g[ls_inds1],
            gtd[ls_inds1],
        )
        hi_t[ls_inds1], hi_f[ls_inds1], hi_gtd[ls_inds1] = (
            curr_t[ls_inds1],
            curr_f[ls_inds1],
            curr_gtd[ls_inds1],
        )
        lo_t[ls_inds2], lo_f[ls_inds2], lo_g[ls_inds2], lo_gtd[ls_inds2] = (
            curr_t[ls_inds2],
            curr_f[ls_inds2],
            curr_g[ls_inds2],
            curr_gtd[ls_inds2],
        )
        hi_t[ls_inds2], hi_f[ls_inds2], hi_gtd[ls_inds2] = (
            0,
            f[ls_inds2],
            gtd[ls_inds2],
        )

        insuf_progress = torch.zeros(
            (len(active_inds),), dtype=torch.bool, device=x.device
        )
        not_done = torch.logical_not(done_inds)
        ls_iter = 0
        while torch.any(not_done) and ls_iter < max_ls:
            b_min = torch.minimum(lo_t, hi_t)
            b_max = torch.maximum(lo_t, hi_t)
            done_inds[(b_max - b_min) * d_norm < tolerance_change] = True
            not_done = torch.logical_not(done_inds)
            if not torch.any(not_done):
                break
            not_done_inds = torch.nonzero(not_done).view(-1)

            t = _cubic_interpolate_batch(
                lo_t[not_done],
                lo_f[not_done],
                lo_gtd[not_done],
                hi_t[not_done],
                hi_f[not_done],
                hi_gtd[not_done],
            )
            eps = 0.1 * (b_max - b_min)

            near_bmax = b_max[not_done] - t < eps[not_done]
            near_bmin = t - b_min[not_done] < eps[not_done]
            near = torch.logical_or(near_bmax, near_bmin)

            force = torch.logical_or(
                insuf_progress[not_done],
                torch.logical_or(
                    t >= b_max[not_done],
                    t <= b_min[not_done],
                ),
            )

            to_adjust = torch.logical_and(near, force)
            to_mark = torch.logical_and(near, torch.logical_not(force))

            not_near = torch.logical_not(near)
            insuf_progress[not_done_inds[to_mark]] = True
            insuf_progress[not_done_inds[to_adjust]] = False
            insuf_progress[not_done_inds[not_near]] = False

            adjust_bmax = torch.logical_and(to_adjust, near_bmax)
            adjust_bmin = torch.logical_and(to_adjust, near_bmin)

            t[adjust_bmax] = (b_max - eps)[not_done_inds[adjust_bmax]]
            t[adjust_bmin] = (b_min + eps)[not_done_inds[adjust_bmin]]

            inds = active_inds[not_done_inds]
            f_new, g_new = fun_and_grad(
                (x[not_done_inds] + t[:, None] * d[not_done_inds]).reshape(
                    -1, *x_shape
                ),
                inds,
            )
            f_new = f_new.view(-1)
            g_new = g_new.flatten(1, -1)
            gtd_new = torch.sum(g_new * d[not_done_inds], 1)
            ls_iter += 1

            inds = f_new > f_ref[not_done_inds] + c1 * t * gtd[not_done_inds]
            not_inds = torch.logical_not(inds).nonzero().view(-1)
            inds = inds.nonzero().view(-1)
            inds2 = f_new[inds] < lo_f[not_done_inds[inds]]
            inds2_ = not_done_inds[inds[inds2]]
            hi_t[inds2_], hi_f[inds2_], hi_gtd[inds2_] = (
                lo_t[inds2_],
                lo_f[inds2_],
                lo_gtd[inds2_],
            )
            lo_t[inds2_], lo_f[inds2_], lo_g[inds2_], lo_gtd[inds2_] = (
                t[inds[inds2]],
                f_new[inds[inds2]],
                g_new[inds[inds2]],
                gtd_new[inds[inds2]],
            )
            not_inds2 = torch.logical_not(inds2)
            not_inds2_ = not_done_inds[inds[not_inds2]]
            hi_t[not_inds2_], hi_f[not_inds2_], hi_gtd[not_inds2_] = (
                t[inds[not_inds2]],
                f_new[inds[not_inds2]],
                gtd_new[inds[not_inds2]],
            )

            inds3 = gtd_new[not_inds].abs() <= -c2 * gtd[not_done_inds[not_inds]]
            inds3_ = not_done_inds[not_inds[inds3]]
            done_inds[inds3_] = True
            change = torch.logical_and(
                torch.logical_not(inds3),
                gtd_new[not_inds]
                * (hi_t[not_done_inds[not_inds]] - lo_t[not_done_inds[not_inds]])
                >= 0,
            )
            change_ = not_done_inds[not_inds[change]]
            hi_t[change_], hi_f[change_], hi_gtd[change_] = (
                lo_t[change_],
                lo_f[change_],
                lo_gtd[change_],
            )

            lo_update = not_done_inds[not_inds]
            lo_t[lo_update], lo_f[lo_update], lo_g[lo_update], lo_gtd[lo_update] = (
                t[not_inds],
                f_new[not_inds],
                g_new[not_inds],
                gtd_new[not_inds],
            )

        f_new = lo_f
        g_new = lo_g
        t = lo_t
        Q_old = Q[active_inds]
        Q[active_inds] = eta * Q_old + 1
        C[active_inds] = (eta * Q_old * C[active_inds] + f_new) / Q[active_inds]
        s = t[:, None] * d
        y = g_new - g
        for i, ind in enumerate(active_inds):
            hess[ind].update(s[i], y[i])

        x_new = x + s

        residual = g_new.norm(dim=-1) / g_scale[active_inds]
        stationarity[active_inds] = residual
        if callback is not None:
            callback(active_inds, f_new, residual)

        finished = residual <= tol
        converged[active_inds[finished]] = True
        out[active_inds[finished]] = x_new[finished].view(-1, *x_shape)
        remaining = torch.logical_not(finished)
        active_inds = active_inds[remaining]
        if len(active_inds) == 0:
            break
        f = f_new[remaining]
        x = x_new[remaining]
        g = g_new[remaining]
        t = lr * torch.ones_like(t[remaining])

    if len(active_inds) > 0:
        out[active_inds] = x.view(-1, *x_shape)
        stationarity[active_inds] = g.norm(dim=-1) / g_scale[active_inds]

    if return_stats:
        return out, n_iters, converged, {
            "stationarity_all": stationarity,
            "stalled_all": stalled,
        }
    return out, n_iters, converged


def solve(objective, *, step_size, max_iter, tol, track_history=False, **options):
    """Solve a smooth reconstruction objective and return its minimizer and statistics.

    L-BFGS uses its own line search; ``step_size`` is unused.
    """
    if objective["prox_g"] is not None:
        raise ValueError("L-BFGS does not support prox_data_fidelity=True")
    history = IterationHistory(objective["x"]) if track_history else None
    rec, steps, converged, stats = lbfgs_semibatched(
        objective["f_and_nabla"], objective["x"], lr=1.0,
        max_iter=max_iter, tol=tol, return_stats=True, callback=history, **options,
    )
    if history is not None:
        stats["history"] = history.stats()
    return rec, dict(
        steps=steps.max().item(), steps_all=steps, converged=converged,
        **stats,
    )