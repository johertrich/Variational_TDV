"""Backend configuration, seeding, image cropping, and metric helpers for evaluation."""

import random

import numpy as np
import torch

from deepinv.loss.metric import PSNR, SSIM


tdv_backend = "triton"


def add_backend_argument(parser):
    """The --backend option, defaulting to tdv_backend."""
    parser.add_argument("--backend", choices=["eager", "triton"], default=tdv_backend,
                        help="TDV backend: the eager torch modules or the Triton kernels (default: %(default)s)")


def default_precision(method):
    """fp32 precision of a job without --precision: tf32 for gstdv_panoc, ieee otherwise."""
    return "tf32" if method == "gstdv_panoc" else "ieee"


def add_precision_argument(parser):
    """The --precision option; None selects default_precision of the job's method."""
    parser.add_argument("--precision", choices=["ieee", "tf32"],
                        help="fp32 precision of matmuls and cuDNN (default: tf32 for gstdv_panoc, ieee otherwise)")


_fp32_flags = (
    torch.backends.cuda.matmul,
    torch.backends.cudnn,
    torch.backends.cudnn.conv,
    torch.backends.cudnn.rnn,
)


def configure_backend(fp32_precision):
    """Process-wide torch settings, set before anything is computed (per job in tuning and evaluation).

    Dynamo/inductor knobs for the compiled TDV cores, nondeterministic cuDNN algorithms (they differ from the
    deterministic ones only by fp32 rounding and are considerably faster) without the autotuner, and the
    fp32 precision ("ieee" or "tf32") of matmuls and cuDNN, through the per-backend fp32_precision API (the
    CUDA-wide flag too: compiled Triton convolutions read it). Nothing else changes these settings.
    """
    torch._dynamo.config.recompile_limit = 32
    torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    for flag in _fp32_flags:
        flag.fp32_precision = fp32_precision


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    """DataLoader worker init function to seed NumPy and Python random modules in worker processes."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


_mri_psnr_metric = PSNR(max_pixel=None, reduction="mean")
_mri_ssim_metric = SSIM(max_pixel=None, reduction="mean")


def compute_mri_psnr_ssim(recon, target):
    """
    Compute PSNR and SSIM directly on complex-valued MRI images.
    No magnitude conversion is applied.
    """
    if recon.dim() == 3:
        recon = recon.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)

    psnr_val = _mri_psnr_metric(recon, target).item()
    ssim_val = _mri_ssim_metric(recon, target).item()

    return float(psnr_val), float(ssim_val)


def prep_lpips(recon, x):
    """Clamp to [0, 1] and tile single-channel images to 3 channels for LPIPS."""
    if recon.dim() == 3:
        recon = recon.unsqueeze(0)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    if recon.shape[1] == 2:
        recon = torch.sqrt((recon[:, 0:1] ** 2 + recon[:, 1:2] ** 2).clamp(min=0.0))
    if x.shape[1] == 2:
        x = torch.sqrt((x[:, 0:1] ** 2 + x[:, 1:2] ** 2).clamp(min=0.0))
    r = torch.nan_to_num(recon, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    xx = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    if r.shape[1] == 1:
        return r.tile(1, 3, 1, 1), xx.tile(1, 3, 1, 1)
    return r, xx


def crop_to_factor(x, problem):
    """Crop image spatial dimensions to be divisible by the SR scale factor (Walsh-Hadamard and Fourier compressed
    sensing: the central crop of power-of-two sides)."""
    if problem in ("walsh_cs", "fourier_cs"):
        h, w = x.shape[-2:]
        ch, cw = 1 << (h.bit_length() - 1), 1 << (w.bit_length() - 1)
        return x[..., (h - ch) // 2: (h - ch) // 2 + ch, (w - cw) // 2: (w - cw) // 2 + cw]
    if "super_resolution" in problem:
        factor = int(problem[-1])
        h, w = x.shape[-2:]
        return x[..., : h - (h % factor), : w - (w % factor)]
    return x


def make_psnr(problem):
    # Ignore a 16-pixel border for deblurring problems.
    crop = -16 if "deblurring" in problem else None
    if "CT" in problem or "mri" in problem.lower():
        return PSNR(max_pixel=None, center_crop=crop)
    return PSNR(center_crop=crop)
