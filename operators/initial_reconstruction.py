"""Initial reconstructions from measurements and forward operators."""

import copy

import torch
from deepinv.optim.linear import conjugate_gradient


def bilinear_fill(masked, mask, radius=2):
    """Fill the pixels where ``mask`` is 0 (one mask for all channels, or one per channel) by normalized
    convolution with a bilinear (tent) kernel, keeping the observed ones. Holes farther than ``radius`` from
    any observed pixel are filled with a doubled radius."""
    t = radius + 1 - torch.arange(-radius, radius + 1).abs().to(masked)
    kernel = torch.outer(t, t)[None, None]
    c = masked.shape[1]
    num = torch.nn.functional.conv2d(
        masked, kernel.expand(c, 1, -1, -1), padding=radius, groups=c
    )
    den = torch.nn.functional.conv2d(
        mask, kernel.expand(mask.shape[1], 1, -1, -1), padding=radius, groups=mask.shape[1]
    )
    fill = num / den.clamp_min(torch.finfo(masked.dtype).tiny)
    if (den == 0).any():
        fill = torch.where(den > 0, fill, bilinear_fill(masked, mask, 2 * radius))
    return torch.where(mask > 0, masked, fill)


def build_init_fun(problem, physics):
    """Reconstruction initializer y -> x_init (identical across all methods)."""
    if "deblurring" in problem:
        return lambda y: y
    if problem in ("inpainting", "demosaicing"):
        return lambda y: bilinear_fill(physics.A_adjoint(y), physics.mask)
    if "super_resolution" in problem:
        sf = int(problem[-1])
        return lambda y: physics.A_adjoint(y.clone()) * sf**2
    if "CT" in problem or "fan" in problem:
        # own copy: A_dagger stores its solver settings, which the prox also uses
        init_physics = copy.copy(physics)
        init_physics.set_ls_solver("CG", max_iter=50, tol=1e-4)
        return lambda y: init_physics.A_dagger(y)
    if problem in ("mcmri_x4", "mcmri_x8"):
        return lambda y: mri_initial_reconstruction(y, physics)
    if problem in ("walsh_cs", "fourier_cs"):
        return lambda y: physics.A_adjoint(y)
    raise ValueError(f"Unsupported problem type: {problem}")


@torch.no_grad()
def mri_initial_reconstruction(y, physics, max_iter=100, tol=1e-4):
    """Solve (A* A + D* D)x = A* y with CG; D is the spatial difference operator."""
    rhs = physics.A_adjoint(y)

    def normal_operator(x):
        smoothness = torch.zeros_like(x)
        for dim in (-2, -1):
            difference = torch.diff(x, dim=dim)
            boundary = torch.zeros_like(x.narrow(dim, 0, 1))
            # Zero boundary differences give D* D for the original penalty.
            smoothness -= torch.diff(
                difference, dim=dim, prepend=boundary, append=boundary
            )
        return physics.A_adjoint(physics.A(x)) + smoothness

    return conjugate_gradient(
        normal_operator,
        rhs,
        init=rhs,
        max_iter=max_iter,
        tol=tol,
    ).detach()
