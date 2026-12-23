# PANOC: L-BFGS directions on the forward-backward residual, globalized by a line
# search on the forward-backward envelope (FBE), following
#
# L. Stella, A. Themelis, P. Sopasakis, P. Patrinos
# A simple and efficient algorithm for nonlinear model predictive control
# IEEE CDC 2017, https://arxiv.org/abs/1709.06487
#
# with the adaptive stepsize rule of PANOC+ (checked at every trial point), from
#
# A. De Marchi, A. Themelis
# Proximal gradient algorithms under local Lipschitz gradient continuity
# JOTA 2022, https://arxiv.org/abs/2112.13000
#
# and PANOC-lite (line search on the objective at prox points), from
#
# A. Bodard, P. Pas, A. Themelis, P. Patrinos
# PANOC-lite: A simpler and more efficient algorithm for composite minimization
# 2026, https://arxiv.org/abs/2604.14503
#
# The L-BFGS inverse-Hessian approximation is shared with lbfgs_semibatched.
import torch

from ._history import IterationHistory
from .lbfgs import _LBFGSHessian


def panoc_semibatched(
    x0,
    f,
    f_and_nabla,
    g,
    prox_g,
    max_iter=1000,
    L_init=1.0,
    tol=1e-4,
    history_size=10,
    alpha=0.95,
    beta=0.5,
    max_ls=10,
    min_curvature=1e-8,
    callback=None,
):
    """Minimize independent batch objectives ``f(x) + g(x)`` with PANOC.

    ``f`` is smooth (possibly nonconvex) and ``g`` has a cheap proximal operator.
    The callables take the batch indices of their argument, as built by
    ``Reconstructor``: ``f(x, inds)``, ``f_and_nabla(x, inds)``, ``g(x, inds)`` and
    ``prox_g(x, inds, gamma)``.

    Each iteration moves along ``-(1 - tau) r + tau d``, where ``r = x - T(x)`` is
    the residual of the forward-backward step ``T(x) = prox_{gamma g}(x - gamma
    grad f(x))`` and ``d`` the L-BFGS direction on ``r``. ``tau`` is halved until
    the FBE decreases by at least the fraction ``beta`` of the decrease guaranteed
    for ``tau = 0``, the plain forward-backward step. The Lipschitz estimate ``L``
    (step ``gamma = alpha / L``) is doubled whenever the quadratic upper bound of
    ``f`` fails beyond rounding, at the current iterate or at any trial point
    (PANOC+). Testing it only at accepted points would be cheaper, but lets the line
    search accept trial points whose FBE lies far below the objective.

    Differences to the papers: after a stepsize reduction the solve restarts at
    the current iterate (FBE recomputed, L-BFGS memory reset) instead of keeping
    the previous FBE value; iterations stop on a relative instead of an absolute
    residual; the quadratic bound allows rounding slack; the line search falls
    back to the plain forward-backward step after ``max_ls`` halvings.

    ``converged`` requires the fixed-point residual ``||r|| / gamma`` to drop below
    ``tol`` relative to its initial value. A solve stops unconverged after
    ``max_iter`` iterations or once ``L`` has grown by ``1 / eps``.

    ``min_curvature``: L-BFGS pairs need ``s^T y >= min_curvature ||s||^2`` (bounded
    directions, ``||d|| <= D ||r||``, as the convergence theory assumes).

    :return: the forward-backward points ``T(x)``, the per-sample iteration counts
        and the per-sample ``converged`` flags.
    """
    eps = torch.finfo(x0.dtype).eps
    x_shape = x0.shape[1:]
    unflat = lambda v: v.view(-1, *x_shape)
    gamma_shape = [-1] + len(x_shape) * [1]
    active_inds = torch.arange(x0.shape[0], device=x0.device)
    L = torch.as_tensor(L_init, dtype=x0.dtype, device=x0.device).reshape(-1).expand(x0.shape[0]).clone()
    L_max = L / eps

    def forward_backward(x, fx, gx, inds):
        """Forward-backward points; doubles L per sample until the quadratic upper
        bound of f holds up to rounding."""
        xb = torch.empty_like(x)
        todo = torch.arange(len(inds), device=x.device)
        while True:
            t_inds = inds[todo]
            gamma = alpha / L[t_inds]
            xb[todo] = prox_g(
                unflat(x[todo] - gamma[:, None] * gx[todo]), t_inds, gamma.view(gamma_shape)
            ).flatten(1)
            r = x[todo] - xb[todo]
            bound = fx[todo] - (gx[todo] * r).sum(-1) + 0.5 * L[t_inds] * r.square().sum(-1)
            fails = f(unflat(xb[todo]), t_inds).view(-1) > bound + 1e3 * eps * fx[todo].abs()
            fails &= L[t_inds] < L_max[t_inds]
            if not fails.any():
                return xb, x - xb, alpha / L[inds]
            L[t_inds[fails]] *= 2
            todo = todo[fails]

    def envelope(fx, gx, xb, r, gamma, inds):
        return (
            fx
            - (gx * r).sum(-1)
            + r.square().sum(-1) / (2 * gamma)
            + g(unflat(xb), inds).view(-1)
        )

    x = x0.flatten(1).clone()
    fx, gx = f_and_nabla(x0, active_inds)
    fx, gx = fx.view(-1), gx.flatten(1)
    xb, r, gamma = forward_backward(x, fx, gx, active_inds)
    phi = envelope(fx, gx, xb, r, gamma, active_inds)
    res0 = (r.norm(dim=-1) / gamma).clamp(min=torch.finfo(x0.dtype).tiny)
    hess = [_LBFGSHessian(history_size, min_curvature) for _ in range(x0.shape[0])]
    n_iters = torch.zeros_like(active_inds)
    converged = torch.zeros(x0.shape[0], dtype=torch.bool, device=x0.device)

    for _ in range(max_iter):
        residual = r[active_inds].norm(dim=-1) / gamma[active_inds]
        converged[active_inds] = residual < tol * res0[active_inds]
        active_inds = active_inds[
            ~converged[active_inds] & (L[active_inds] < L_max[active_inds])
        ]
        if len(active_inds) == 0:
            break
        n_iters[active_inds] += 1

        # --- Quasi-Newton direction on the forward-backward residual ---
        d = torch.stack([hess[i].solve(r[i]) for i in active_inds.tolist()])

        # --- Backtracking line search on the FBE ---
        decrease = beta * (1 - alpha) / (2 * gamma[active_inds]) * r[active_inds].square().sum(-1)
        L_old = L[active_inds].clone()
        tau = torch.ones_like(decrease)
        ls = torch.arange(len(active_inds), device=x0.device)
        for n_ls in range(max_ls + 1):
            if n_ls == max_ls:
                tau[ls] = 0.0
            inds = active_inds[ls]
            x_new = x[inds] + tau[ls, None] * (d[ls] + r[inds]) - r[inds]
            fx_new, gx_new = f_and_nabla(unflat(x_new), inds)
            fx_new, gx_new = fx_new.view(-1), gx_new.flatten(1)
            xb_new, r_new, gamma_new = forward_backward(x_new, fx_new, gx_new, inds)
            phi_new = envelope(fx_new, gx_new, xb_new, r_new, gamma_new, inds)

            # L increased: restart these solves at x with the new step size
            grew = L[inds] > L_old[ls]
            if grew.any():
                g_inds = inds[grew]
                for i in g_inds.tolist():
                    hess[i] = _LBFGSHessian(history_size, min_curvature)
                xb[g_inds], r[g_inds], gamma[g_inds] = forward_backward(
                    x[g_inds], fx[g_inds], gx[g_inds], g_inds
                )
                phi[g_inds] = envelope(fx[g_inds], gx[g_inds], xb[g_inds], r[g_inds], gamma[g_inds], g_inds)

            accept = ~grew & ((phi_new <= phi[inds] - decrease[ls]) | (tau[ls] == 0))
            a_inds = inds[accept]
            for i, s, y in zip(a_inds.tolist(), x_new[accept] - x[a_inds], r_new[accept] - r[a_inds]):
                hess[i].update(s, y)
            x[a_inds], fx[a_inds], gx[a_inds] = x_new[accept], fx_new[accept], gx_new[accept]
            xb[a_inds], r[a_inds] = xb_new[accept], r_new[accept]
            gamma[a_inds], phi[a_inds] = gamma_new[accept], phi_new[accept]

            ls = ls[~accept & ~grew]
            if len(ls) == 0:
                break
            tau[ls] /= 2

        if callback is not None:
            criterion = r[active_inds].norm(dim=-1) / gamma[active_inds] / res0[active_inds]
            value = fx[active_inds] + g(unflat(x[active_inds]), active_inds).view(-1)
            callback(active_inds, value, criterion)

    converged = r.norm(dim=-1) / gamma < tol * res0
    return unflat(xb), n_iters, converged


def panoc_lite_semibatched(
    x0,
    f_and_nabla,
    g,
    prox_g,
    max_iter=1000,
    L_init=1.0,
    tol=1e-4,
    history_size=10,
    alpha=0.95,
    beta=0.5,
    max_ls=10,
    min_curvature=1e-8,
    eta=0.85,
    return_state=False,
    callback=None,
):
    """Minimize independent batch objectives ``f(x) + g(x)`` (``g`` convex) with PANOC-lite.

    The callables, ``beta``, ``min_curvature``, the stopping rule and the return
    values are those of ``panoc_semibatched`` (without ``f``). ``return_state=True``
    adds the final per-sample L-BFGS inverse estimates of the normal-map Jacobian and
    steps ``gamma`` for reuse by ``Reconstructor.attach``.

    The iterates ``x`` are proximal points. Each iteration forms the forward step
    ``z = x - gamma grad f(x)``, the forward-backward point ``xb = T(x) =
    prox_{gamma g}(z)`` and the L-BFGS direction ``d`` on the normal map
    ``grad f(xb) + (z - xb) / gamma`` at ``z``, and moves to ``prox_{gamma g}(z + tau
    d)``. ``tau`` is halved until the objective lies below the reference ``C`` by the
    fraction ``beta`` of the decrease guaranteed for ``xb``. The quadratic upper bound
    of ``f`` is tested once per iteration, between ``x`` and ``xb``, as in the paper;
    ``alpha < 2`` is required, ``alpha < 1`` gives superlinear convergence.

    Differences to the paper: ``C`` is the nonmonotone Zhang-Hager average of the
    objective with weight ``eta`` in ``[0, 1)``, as in ZeroFPR (``eta = 0`` is the
    monotone rule of the paper); it decreases by at least ``1 - eta`` times the
    required decrease per iteration, so the residuals stay summable. A failed bound
    doubles ``L``, allows rounding slack and resets the L-BFGS memory. After
    ``max_ls`` halvings the iteration takes ``xb``, unconditionally (in exact
    arithmetic ``xb`` passes the test). Trial points are evaluated with their
    gradient, which the next iteration needs if they are accepted. Iterations stop
    on a relative residual.
    """
    eps = torch.finfo(x0.dtype).eps
    x_shape = x0.shape[1:]
    unflat = lambda v: v.view(-1, *x_shape)
    gamma_shape = [-1] + len(x_shape) * [1]
    active_inds = torch.arange(x0.shape[0], device=x0.device)
    L = torch.as_tensor(L_init, dtype=x0.dtype, device=x0.device).reshape(-1).expand(x0.shape[0]).clone()
    L_max = L / eps

    def prox(v, inds):
        return prox_g(unflat(v), inds, (alpha / L[inds]).view(gamma_shape)).flatten(1)

    def evaluate(v, inds):
        """f, grad f and the objective f + g."""
        fv, gv = f_and_nabla(unflat(v), inds)
        return fv.view(-1), gv.flatten(1), fv.view(-1) + g(unflat(v), inds).view(-1)

    def new_hessian(i):
        hess = _LBFGSHessian(history_size, min_curvature)
        hess.H_diag = float(alpha / L[i])
        return hess

    def residual(inds=slice(None)):
        """Fixed-point residual ``||x - xb|| / gamma``."""
        return (x[inds] - xb[inds]).norm(dim=-1) * L[inds] / alpha

    def forward_backward(inds):
        """``z``, ``xb`` and the normal map of the solves ``inds``; doubles L per
        sample until the quadratic upper bound of f holds up to rounding."""
        while len(inds):
            gamma = (alpha / L[inds])[:, None]
            z[inds] = x[inds] - gamma * gx[inds]
            xb[inds] = prox(z[inds], inds)
            fxb[inds], gxb[inds], phib[inds] = evaluate(xb[inds], inds)
            normal[inds] = gxb[inds] + (z[inds] - xb[inds]) / gamma
            r = xb[inds] - x[inds]
            bound = fx[inds] + (gx[inds] * r).sum(-1) + 0.5 * L[inds] * r.square().sum(-1)
            fails = fxb[inds] > bound + 1e3 * eps * fx[inds].abs()
            inds = inds[fails & (L[inds] < L_max[inds])]
            L[inds] *= 2
            for i in inds.tolist():
                hess[i] = new_hessian(i)

    x = prox(x0.flatten(1), active_inds)
    fx, gx, phi = evaluate(x, active_inds)
    z, xb, gxb, normal = (torch.empty_like(x) for _ in range(4))
    fxb, phib = torch.empty_like(fx), torch.empty_like(phi)
    hess = [new_hessian(i) for i in range(x0.shape[0])]
    reference, weight = phi.clone(), torch.ones_like(phi)
    forward_backward(active_inds)
    res0 = residual().clamp(min=torch.finfo(x0.dtype).tiny)
    n_iters = torch.zeros_like(active_inds)
    converged = torch.zeros(x0.shape[0], dtype=torch.bool, device=x0.device)

    for _ in range(max_iter):
        converged[active_inds] = residual(active_inds) < tol * res0[active_inds]
        active_inds = active_inds[
            ~converged[active_inds] & (L[active_inds] < L_max[active_inds])
        ]
        if len(active_inds) == 0:
            break
        n_iters[active_inds] += 1

        # --- Quasi-Newton direction on the normal map ---
        d = torch.stack([hess[i].solve(normal[i]) for i in active_inds.tolist()])

        # --- Nonmonotone backtracking line search on the objective ---
        L_old, z_old, normal_old = L[active_inds], z[active_inds], normal[active_inds]
        decrease = beta * (2 - alpha) / 2 * L_old / alpha * (x[active_inds] - xb[active_inds]).square().sum(-1)
        tau = torch.ones_like(decrease)
        ls = torch.arange(len(active_inds), device=x0.device)
        for n_ls in range(max_ls + 1):
            inds = active_inds[ls]
            if n_ls == max_ls:
                x_new, fx_new, gx_new, phi_new = xb[inds], fxb[inds], gxb[inds], phib[inds]
            else:
                x_new = prox(z[inds] + tau[ls, None] * d[ls], inds)
                fx_new, gx_new, phi_new = evaluate(x_new, inds)
            accept = (phi_new <= reference[inds] - decrease[ls]) | (n_ls == max_ls)
            a_inds = inds[accept]
            x[a_inds], fx[a_inds], gx[a_inds], phi[a_inds] = (
                x_new[accept], fx_new[accept], gx_new[accept], phi_new[accept]
            )
            ls = ls[~accept]
            if len(ls) == 0:
                break
            tau[ls] /= 2

        q = eta * weight[active_inds] + 1
        reference[active_inds] = (eta * weight[active_inds] * reference[active_inds] + phi[active_inds]) / q
        weight[active_inds] = q
        forward_backward(active_inds)
        kept = L[active_inds] == L_old
        for i, s, y in zip(active_inds[kept].tolist(), z[active_inds[kept]] - z_old[kept],
                           normal[active_inds[kept]] - normal_old[kept]):
            hess[i].update(s, y)

        if callback is not None:
            callback(active_inds, phi[active_inds], residual(active_inds) / res0[active_inds])

    converged = residual() < tol * res0
    result = unflat(xb), n_iters, converged
    return (*result, {"hessians": hess, "gamma": alpha / L}) if return_state else result


def _solve(solver, objective, smooth, *, step_size, max_iter, tol, track_history=False, **options):
    if objective["prox_g"] is None:
        raise ValueError("PANOC and PANOC-lite require prox_data_fidelity=True")
    history = IterationHistory(objective["x"]) if track_history else None
    rec, steps, converged, *memory = solver(
        objective["x"], *smooth, objective["g"], objective["prox_g"],
        L_init=1 / step_size, max_iter=max_iter, tol=tol, callback=history, **options,
    )
    stats = dict(
        steps=steps.max().item(), steps_all=steps, converged=converged, **(memory[0] if memory else {}),
    )
    if history is not None:
        stats["history"] = history.stats()
    return rec, stats


def solve(objective, **kwargs):
    """Solve a proximal reconstruction objective with PANOC and return its minimizer and statistics."""
    return _solve(panoc_semibatched, objective, (objective["f"], objective["f_and_nabla"]), **kwargs)


def solve_lite(objective, **kwargs):
    """Solve with PANOC-lite; statistics include reusable L-BFGS state unless return_state=False."""
    kwargs.setdefault("return_state", True)
    return _solve(panoc_lite_semibatched, objective, (objective["f_and_nabla"],), **kwargs)