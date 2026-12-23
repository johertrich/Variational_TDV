from deepinv.physics import (
    Denoising,
    GaussianNoise,
    Tomography,
    TomographyWithAstra,
    Inpainting,
    Downsampling,
    BlurFFT,
    LogPoissonNoise,
    SinglePixelCamera,
    LinearPhysics,
    Demosaicing,
)
from deepinv.physics.singlepixel import hadamard_2d_ishift
from deepinv.optim import L2, LogPoissonLikelihood
from deepinv.utils import load_degradation
from dataset import variable_size_datasets
import torch
import deepinv as dinv
from .ptychography import get_Ptychography_operator


def walsh_mask(size, keep, generator=None, device="cpu"):
    """Variable-density random mask of the 2D Walsh-Hadamard coefficients (in the natural order of
    SinglePixelCamera) keeping the fraction ``keep`` on average (a float, or one per sample for a batch of masks):
    the coefficient at sequency (u, v) is kept with probability min(1, c / (1 + 8 |(u, v)| / max(H, W))^2), so the
    lowest sequencies are nearly always measured. ``generator`` must live on ``device``."""
    H, W = size
    keep = torch.as_tensor(keep, dtype=torch.float32, device=device).reshape(-1, 1, 1, 1)
    u = torch.arange(H, device=device, dtype=torch.float32).view(-1, 1)
    v = torch.arange(W, device=device, dtype=torch.float32).view(1, -1)
    density = (1 + 8 * torch.sqrt(u**2 + v**2) / max(H, W)) ** -2
    low, high = torch.zeros_like(keep), torch.full_like(keep, 1 / float(density.min()))
    for _ in range(50):
        c = (low + high) / 2
        too_many = (c * density).clamp(max=1).mean(dim=(-2, -1), keepdim=True) > keep
        low, high = torch.where(too_many, low, c), torch.where(too_many, c, high)
    probability = (low * density).clamp(max=1)
    mask = torch.rand(probability.shape, generator=generator, device=device) < probability
    return hadamard_2d_ishift(mask.float())


def cfa_mask(size, batch=1, random_fraction=0.5, generator=None, device="cpu"):
    """Colour filter arrays, one colour per pixel, shape (batch, 3, H, W): a share ``random_fraction`` of the samples
    draws the colour of every pixel at random, the others are Bayer patterns (green on a checkerboard, red and blue
    alternating rows on the rest) at a random phase. The draws use a CPU ``generator``."""
    H, W = size
    y = torch.arange(H, device=device).view(-1, 1)
    x = torch.arange(W, device=device).view(1, -1)
    masks = []
    for _ in range(batch):
        if float(torch.rand((), generator=generator)) < random_fraction:
            channel = torch.randint(3, (H, W), generator=generator).to(device)
        else:
            dy, dx = (int(v) for v in torch.randint(2, (2,), generator=generator))
            yy, xx = (y + dy) % 2, (x + dx) % 2
            channel = torch.where(yy == xx, 1, torch.where(yy == 0, 0, 2))
        masks.append(torch.nn.functional.one_hot(channel, 3).permute(2, 0, 1).float())
    return torch.stack(masks)


def fourier_mask(size, keep, center=0.08, generator=None, device="cpu"):
    """Cartesian k-space mask of the orthonormal 2D FFT (lines of constant frequency along the first image axis, in
    the unshifted FFT order) keeping the fraction ``keep`` of the lines on average (a float, or one per sample for a
    batch of masks): the ``center`` fraction of the lowest frequencies always, the others at random, each line with
    its negative frequency (Hermitian-symmetric, so that A^T A is diagonal in Fourier for real images). ``generator``
    must live on ``device``."""
    H, W = size
    keep = torch.as_tensor(keep, dtype=torch.float32, device=device).reshape(-1, 1)
    frequency = torch.arange(H, device=device)
    frequency = torch.minimum(frequency, H - frequency)
    low = frequency <= max(1, round(center * H)) // 2
    rest = (keep * H - low.sum()).clamp(min=0) / (~low).sum()
    draw = torch.rand(keep.shape[0], H // 2 + 1, generator=generator, device=device)
    lines = low | (draw[:, frequency] < rest)
    return lines.float()[:, None, :, None].expand(-1, 1, H, W).contiguous()


class FourierSubsampling(LinearPhysics):
    """Undersampled Fourier measurements of real single-channel images: y = M F x with the orthonormal 2D FFT F and a
    Hermitian-symmetric 0/1 mask M (fourier_mask, shape (B or 1, 1, H, W)), as (real, imaginary) channels; noise only
    on the measured coefficients. The adjoint is the real part of F^* M y; the prox of the l2 data term is exact."""

    def __init__(self, mask, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("mask", mask)

    def A(self, x, **kwargs):
        y = self.mask[:, 0] * torch.fft.fft2(x[:, 0], norm="ortho")
        return torch.stack([y.real, y.imag], dim=1)

    def A_adjoint(self, y, **kwargs):
        return torch.fft.ifft2(self.mask[:, 0] * torch.complex(y[:, 0], y[:, 1]), norm="ortho").real[:, None]

    def noise(self, x, **kwargs):
        return x + self.mask * (self.noise_model(x, **kwargs) - x)

    def prox_l2(self, z, y, gamma, **kwargs):
        gamma = torch.as_tensor(gamma, dtype=z.dtype, device=z.device).reshape(-1, *([1] * (z.dim() - 2)))
        m = self.mask[:, 0]
        u = torch.fft.fft2(z[:, 0], norm="ortho") + gamma * m * torch.complex(y[:, 0], y[:, 1])
        return torch.fft.ifft2(u / (1 + gamma * m), norm="ortho").real[:, None]


def get_operator(problem, device, log_sigma=False, img_size=(3, 256, 256)):
    if problem == "Denoising":
        noise_level = 25 / 255
        if log_sigma:
            print(f"noise level bilevel (get_operator): {noise_level}")
        physics = Denoising(noise_model=GaussianNoise(sigma=noise_level))
    elif problem == "CT_LogPoisson":
        N0=1024
        mu=4.22
        angles=128
        mu=mu*1.7672
        gain = 1/1000
        physics = Tomography(
            angles=angles,
            img_width=362,
            circle=False,
            device=device,
            noise_model=LogPoissonNoise(mu=mu, N0=N0),
            normalize=True,
        )
        mean_val = physics.A(torch.ones((1,1,362,362), device=device)).mean()
        physics.noise_model.mu=physics.noise_model.mu/mean_val
    elif problem == "CT":
        physics = get_ct_operator(device, noise_model=GaussianNoise(sigma=0.7))

        def fbp(y):
            out = physics.iradon(y)
            out = out[:, :, 2:-2, 2:-2]
            return torch.nn.functional.pad(out, (2, 2, 2, 2), mode="replicate")

        physics.A_dagger = fbp
    elif problem in ("mcmri_x4", "mcmri_x8"):
        physics = get_mcmri_physics(
            acceleration=int(problem[-1]), device=device,
            img_size=img_size[-2:], n_coils=15, noise_sigma=5e-4, seed=0,
        )
    elif "ptychography" in problem:
        num_probes = int(problem[-5:-3])
        noise_alpha = float(problem[-2:])
        physics = get_Ptychography_operator(
            (img_size[-2], img_size[-1]), num_probes=num_probes, device=device, noise_alpha=noise_alpha
        )
    elif problem == "inpainting":
        # Fixed seed and threshold preserve the benchmark mask.
        mask = torch.rand(
            1,
            1,
            img_size[-2],
            img_size[-1],
            generator=torch.Generator().manual_seed(42),
        ) > 0.6
        physics = Inpainting(
            mask=mask.to(device).float(),
            img_size=img_size,
            device=device,
            noise_model=GaussianNoise(sigma=0.05),
        )
    elif problem == "walsh_cs":
        physics = SinglePixelCamera(m=1, img_size=img_size, device=device, noise_model=GaussianNoise(sigma=0.05))
        physics.mask = walsh_mask(img_size[-2:], 0.25, generator=torch.Generator().manual_seed(42)).to(device)
    elif problem == "fourier_cs":
        if img_size[0] != 1:
            raise ValueError("fourier_cs is defined for single-channel images")
        physics = FourierSubsampling(
            fourier_mask(img_size[-2:], 0.25, generator=torch.Generator().manual_seed(42)).to(device),
            noise_model=GaussianNoise(sigma=0.05),
        ).to(device)
    elif problem == "demosaicing":
        if img_size[0] != 3:
            raise ValueError("demosaicing is defined for colour images")
        physics = Demosaicing(img_size=img_size, pattern="bayer", device=device,
                              noise_model=GaussianNoise(sigma=0.05))
    elif problem in ("super_resolution2", "super_resolution4"):
        physics = Downsampling(
            factor=int(problem[-1]),
            img_size=img_size,
            filter="gaussian",
            device=device,
            noise_model=GaussianNoise(sigma=0.05),
        )
    elif problem == "deblurring":
        kernel = load_degradation(
            name="Levin09.npy", index=1, download=False, data_dir="dataset"
        ).to(torch.float32)
        kernel = kernel.unsqueeze(0).unsqueeze(0)
        physics = BlurFFT(
            img_size=img_size,
            filter=kernel,
            device=device,
            noise_model=GaussianNoise(sigma=0.05),
        )
    elif problem in ("fan_8", "fan_16", "fan_32", "fan_64", "fan_128"):
        num_angles = int(problem[4:])
        print("Use tomography with fan-beam, num angles:", num_angles)
        angles = torch.linspace(0, 180, steps=num_angles + 1, device=device)[:-1]
        physics = TomographyWithAstra(
            angles=angles,
            img_size=(img_size[-2], img_size[-1]),
            noise_model=GaussianNoise(sigma=0.01),
            device=device,
            normalize=True,
            n_detector_pixels=2 * img_size[-1],
            geometry_parameters={"source_radius": 800.0, "detector_radius": 200.0},
            geometry_type="fanbeam",
        )
    elif problem in ("CT_8", "CT_16", "CT_32", "CT_64", "CT_128"):
        num_angles = int(problem[3:])
        print("Use tomography with sparse view, num angles:", num_angles)
        angles = torch.linspace(0, 180, steps=num_angles + 1, device=device)[:-1]
        physics = TomographyWithAstra(
            angles=angles,
            noise_model=GaussianNoise(sigma=0.01),
            img_size=(img_size[-2], img_size[-1]),
            device=device,
            normalize=True,
        )
    elif problem in ("RAM_super_resolution2", "RAM_super_resolution4"):
        physics = Downsampling(
            img_size=img_size,
            factor=int(problem[-1]),
            filter="bicubic",
            device=device,
            noise_model=GaussianNoise(sigma=0.01),
        )
    elif "RAM_deblurring" in problem:
        difficulty = problem.rpartition("_")[-1]
        physics = get_RAM_deblurring(device, difficulty, img_size)
    elif "RAM_motion_deblurring" in problem:
        difficulty = problem.rpartition("_")[-1]
        physics = get_RAM_motion_deblurring(device, difficulty, img_size)
    else:
        raise ValueError(f"Unsupported problem: {problem}")
    data_fidelity = LogPoissonLikelihood(mu=mu, N0=N0) if problem == "CT_LogPoisson" else L2(sigma=1.0)
    return physics, data_fidelity


def image_operator(problem, dataset, img_size, physics, data_fidelity, device):
    """Operator and data fidelity for one image: rebuilt at ``img_size`` for datasets whose
    images differ in size, the shared ``physics`` and ``data_fidelity`` otherwise."""
    if dataset not in variable_size_datasets:
        return physics, data_fidelity
    return get_operator(problem, device, img_size=img_size)


def get_ct_operator(device, normalize=False, noise_model=None):
    """Shared sparse-view CT geometry (get_operator + normalized-CT rescaling)."""
    return Tomography(
        angles=60,
        img_width=362,
        circle=False,
        device=device,
        noise_model=noise_model,
        normalize=normalize,
    )


def ct_normalized_physics(physics, val_dataset, device):
    """Rebuild CT physics with normalize=True; rescale noise by the operator norm.
    Proxes are solved by CG to tol 1e-5 (at most 500 iterations)."""
    norm = physics.compute_norm(val_dataset[0].to(device).unsqueeze(0)).sqrt().item()
    physics = get_ct_operator(
        device, normalize=True, noise_model=physics.noise_model
    )
    physics.noise_model.sigma = physics.noise_model.sigma / norm
    physics.set_ls_solver("CG", max_iter=500, tol=1e-5)
    return physics


def create_cartesian_mask(shape, acceleration=4, center_fraction=None, seed=42):
    """Create standard Cartesian 1D subsampling mask for accelerated MRI.
    shape: (..., H, W)
    """
    if center_fraction is None:
        center_fraction = 0.04 if acceleration >= 8 else 0.08

    H, W = shape[-2], shape[-1]
    g = torch.Generator().manual_seed(seed)

    num_low_freqs = int(round(W * center_fraction))
    prob = max(0.0, min(1.0, (W / acceleration - num_low_freqs) / (W - num_low_freqs)))

    mask = torch.rand(W, generator=g) < prob
    pad = (W - num_low_freqs + 1) // 2
    mask[pad : pad + num_low_freqs] = True

    return mask.view(1, 1, 1, W).expand(1, 1, H, W).contiguous().float()


def get_mcmri_physics(acceleration=8, device="cuda", img_size=(320, 320), n_coils=15, noise_sigma=5e-4, seed=42):
    """Multi-coil accelerated MRI physics operator with synthetic sensitivity maps."""
    center_fraction = 0.08 if acceleration <= 4 else 0.04
    mask = create_cartesian_mask(
        (1, 1, img_size[-2], img_size[-1]),
        acceleration=acceleration,
        center_fraction=center_fraction,
        seed=seed,
    ).to(device)
    noise = GaussianNoise(sigma=noise_sigma) if noise_sigma > 0 else None

    physics = dinv.physics.MultiCoilMRI(
        mask=mask,
        coil_maps=n_coils,
        noise_model=noise,
        img_size=img_size,
        device=device,
    )
    return physics


def get_RAM_deblurring(device, difficulty, img_size):
    assert difficulty in ['easy', 'medium', 'hard'], "unknown difficulty"
    psf_size = 31

    params_gaussian_blur = {
        'easy': {'sigma_blur': 1, 'sigma': 0.01},
        'medium': {'sigma_blur': 2, 'sigma': 0.05},
        'hard': {'sigma_blur': 4, 'sigma': 0.1},
    }
    sigma = params_gaussian_blur[difficulty]['sigma']

    gaussian_filter = dinv.physics.functional.gaussian_blur(psf_size=(psf_size, psf_size), sigma=params_gaussian_blur[difficulty]['sigma_blur'])

    # define physics
    physics = dinv.physics.BlurFFT(img_size=img_size,
                                filter=gaussian_filter,
                                noise_model=dinv.physics.GaussianNoise(sigma=sigma),
                                padding="circular",
                                device=device)

    return physics

def get_RAM_motion_deblurring(device, difficulty, img_size):
    assert difficulty in ['easy', 'medium', 'hard'], "unknown difficulty"
    psf_size = 31
    g = torch.Generator(device=device)
    g.manual_seed(1234)

    params_motion = {
        'easy': {'l': 0.1, 's': 0.1, 'sigma': 0.01},
        'medium':{'l': 0.6, 's': 0.5, 'sigma': 0.05},
        'hard': {'l': 1.2, 's': 1.0, 'sigma': 0.1}
    }


    l = params_motion[difficulty]['l']
    s = params_motion[difficulty]['s']
    sigma = params_motion[difficulty]['sigma']

    generator_motion = dinv.physics.generator.MotionBlurGenerator((psf_size, psf_size), l=l, sigma=s, device=device, rng=g)
    # define physics
    physics = dinv.physics.BlurFFT(img_size=img_size,
                                noise_model=dinv.physics.GaussianNoise(sigma=sigma),
                                filter=generator_motion.step(batch_size=1)["filter"],
                                padding="circular",
                                device=device)

    return physics
