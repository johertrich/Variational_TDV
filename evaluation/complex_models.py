"""Adapt real-valued regularizers and denoisers to complex images."""

import torch


class ComplexTDVWrapper(torch.nn.Module):
    """Wraps a 1-channel grayscale TDV regularizer to regularize 2-channel (real, imag) complex MRI images."""

    def __init__(self, base_regularizer):
        super().__init__()
        self.base = base_regularizer

    def forward(self, x, sigma=None):
        return self.fn(x, sigma)

    def energy(self, x, sigma=None):
        return self.base.energy(x[:, 0:1], sigma) + self.base.energy(x[:, 1:2], sigma)

    def fn(self, x, sigma=None):
        return self.energy(x, sigma).sum(dim=(1, 2, 3))

    def grad(self, x, get_energy=False, sigma=None):
        real = self.base.grad(x[:, 0:1], get_energy=get_energy, sigma=sigma)
        imag = self.base.grad(x[:, 1:2], get_energy=get_energy, sigma=sigma)
        if get_energy:
            e_r, g_r = real
            e_i, g_i = imag
            return e_r + e_i, torch.cat([g_r, g_i], dim=1)
        return torch.cat([real, imag], dim=1)

    def hvp(self, x, sigma, v, ctx=None, *, input_precision=None):
        """Apply the base Hessian independently to real and imaginary components."""
        contexts = (None, None) if ctx is None else ctx
        options = {} if input_precision is None else {"input_precision": input_precision}
        real, real_ctx = self.base.hvp(x[:, :1], sigma, v[:, :1], ctx=contexts[0], **options)
        imag, imag_ctx = self.base.hvp(x[:, 1:2], sigma, v[:, 1:2], ctx=contexts[1], **options)
        return torch.cat((real, imag), dim=1), (real_ctx, imag_ctx)


class ComplexDenoiserWrapper(torch.nn.Module):
    """Denoise real/imaginary components with a one- or three-channel real model."""

    def __init__(self, base_denoiser, channels=1):
        super().__init__()
        self.denoiser = base_denoiser
        self.channels = channels

    def _extract_sigma(self, args, kwargs):
        if len(args) > 0:
            sigma = args[0]
            other_args = args[1:]
        else:
            sigma = kwargs.get("sigma", kwargs.get("sigma_denoiser", None))
            other_args = ()
        other_kwargs = {k: v for k, v in kwargs.items() if k not in ("sigma", "sigma_denoiser")}
        return sigma, other_args, other_kwargs

    def _prepare_inputs(self, x, sigma=None):
        B = x.shape[0]
        x_stacked = torch.cat([x[:, 0:1], x[:, 1:2]], dim=0)

        if self.channels != 1:
            x_stacked = x_stacked.repeat(1, self.channels, 1, 1)

        sigma_stacked = sigma
        if isinstance(sigma, torch.Tensor):
            if sigma.ndim == 0:
                sigma_stacked = sigma.view(1).repeat(2 * B)
            elif sigma.shape[0] == B:
                sigma_stacked = torch.cat([sigma, sigma], dim=0)
            elif sigma.shape[0] == 1:
                sigma_stacked = sigma.repeat(2 * B, *([1] * (sigma.ndim - 1)))

        return B, x_stacked, sigma_stacked

    def forward(self, x, *args, **kwargs):
        sigma, other_args, other_kwargs = self._extract_sigma(args, kwargs)
        B, x_stacked, sigma_stacked = self._prepare_inputs(x, sigma)

        if sigma_stacked is not None:
            out_stacked = self.denoiser(x_stacked, sigma_stacked, *other_args, **other_kwargs)
        else:
            out_stacked = self.denoiser(x_stacked, *other_args, **other_kwargs)

        if self.channels != 1:
            out_stacked = out_stacked.mean(dim=1, keepdim=True)
        return torch.cat([out_stacked[:B], out_stacked[B:]], dim=1)

    def potential(self, x, *args, **kwargs):
        sigma, other_args, other_kwargs = self._extract_sigma(args, kwargs)
        B, x_stacked, sigma_stacked = self._prepare_inputs(x, sigma)

        if hasattr(self.denoiser, "potential"):
            if sigma_stacked is not None:
                pot = self.denoiser.potential(x_stacked, sigma_stacked, *other_args, **other_kwargs)
            else:
                pot = self.denoiser.potential(x_stacked, *other_args, **other_kwargs)

            if isinstance(pot, torch.Tensor) and pot.ndim > 0 and pot.shape[0] == 2 * B:
                pot = pot[:B] + pot[B:]
            return pot / self.channels if self.channels != 1 else pot
        raise AttributeError(f"Base denoiser {type(self.denoiser)} does not implement 'potential'.")

    def grad(self, x, *args, **kwargs):
        sigma, other_args, other_kwargs = self._extract_sigma(args, kwargs)
        B, x_stacked, sigma_stacked = self._prepare_inputs(x, sigma)

        if hasattr(self.denoiser, "grad"):
            if sigma_stacked is not None:
                g = self.denoiser.grad(x_stacked, sigma_stacked, *other_args, **other_kwargs)
            else:
                g = self.denoiser.grad(x_stacked, *other_args, **other_kwargs)
            if self.channels != 1:
                g = g.mean(dim=1, keepdim=True)
            return torch.cat([g[:B], g[B:]], dim=1)
        elif hasattr(self.denoiser, "forward"):
            return x - self.forward(x, *args, **kwargs)
        raise AttributeError(f"Base denoiser {type(self.denoiser)} does not implement 'grad' or 'forward'.")

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.denoiser, name)
