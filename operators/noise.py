import torch


class _AddFixedNoise(torch.nn.Module):
    def __init__(self, noise):
        super().__init__()
        self.noise = noise

    def forward(self, x, **kwargs):
        return x + self.noise


def add_noise(physics, y_clean, sigma, generator=None):
    """Noisy measurement y_clean + sigma * n, n ~ N(0, I) from ``generator`` (global RNG if None),
    passed through the operator's own noise handling as in ``physics(x)``: e.g. inpainting keeps
    noise only on the observed pixels. ``sigma`` is a float or a per-sample broadcastable tensor."""
    noise = sigma * torch.randn(
        y_clean.shape, dtype=y_clean.dtype, device=y_clean.device, generator=generator,
    )
    if not hasattr(physics, "noise_model"):
        return y_clean + noise
    noise_model = physics.noise_model
    physics.noise_model = _AddFixedNoise(noise)
    try:
        return physics.sensor(physics.noise(y_clean))
    finally:
        physics.noise_model = noise_model
