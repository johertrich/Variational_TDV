"""Evaluate a reconstruction callback on noisy test images."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from deepinv.loss.metric import PSNR, LPIPS
from tqdm import tqdm

from .output import save_comparison_panel, save_image_files
from .utils import prep_lpips, set_seed


def evaluate(
    dataset,
    regularizer,
    reconstruct,
    *,
    only_first=False,
    adaptive_range=False,
    device="cuda" if torch.cuda.is_available() else "cpu",
    save_path=None,
    save_png=False,
    sigma=25 / 255,
    base_seed=0,
):
    """Evaluate ``reconstruct(y, sigma) -> (reconstruction, stats)``.

    ``sigma`` sets the measurement noise and is passed to the callback as a tensor.
    The callback selects GSD or calls a configured ``Reconstructor`` with its physics.
    ``regularizer`` is put in evaluation mode and its parameters are frozen.
    Returns mean PSNR and the first image, observation, and reconstruction.
    """
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    psnr = PSNR(max_pixel=None) if adaptive_range else PSNR()
    lpips = LPIPS(device=device, reduction="mean")

    set_seed(base_seed)

    regularizer.eval()
    for p in regularizer.parameters():
        p.requires_grad_(False)

    psnrs = []
    lpips_vals = []
    infos = []
    x_out = None
    y_out = None
    recon_out = None
    sigma = torch.as_tensor(sigma, device=device, dtype=torch.float32)
    progress_bar = tqdm(enumerate(dataloader))
    for i, x in progress_bar:

        x = x.to(device=device, dtype=torch.float32)

        noise_generator = torch.Generator(device="cpu")
        noise_generator.manual_seed(base_seed + i)
        noise = torch.randn(
            x.shape,
            generator=noise_generator,
            dtype=torch.float32,
            device="cpu",
        ).to(device)
        list_of_ones = [1] * (x.ndim - 1)
        sigma_broadcasted = sigma.reshape(x.shape[0], *list_of_ones)
        y = x + sigma_broadcasted * noise

        recon, info = reconstruct(y, sigma)

        psnrs.append(psnr(recon, x).squeeze().item())
        r, xx = prep_lpips(recon, x)
        lpips_vals.append(lpips(r, xx).squeeze().item())
        infos.append(info)

        if save_path is not None:
            save_comparison_panel(save_path, i, x, recon, y, psnrs[-1])
        if save_png and save_path is not None:
            save_image_files(save_path, i, {"reco_": recon})

        if i == 0:
            y_out = y
            x_out = x
            recon_out = recon

        description = f"Mean PSNR: {np.mean(psnrs):.2f}, Last PSNR: {psnrs[-1]:.2f}"
        if "steps" in info:
            description += f", steps: {info['steps']}"
        progress_bar.set_description(description)
        if only_first:
            break

    mean_psnr = np.mean(psnrs)
    print(f"Mean PSNR over the test set: {mean_psnr:.2f}")
    if infos and "steps" in infos[0]:
        mean_iters = np.mean([info["steps"] for info in infos])
        print(f"Mean iterations over the test set: {mean_iters:.2f}")
    if infos and "L" in infos[0]:
        mean_Lip = np.mean([info["L"].cpu() for info in infos])
        print(f"Mean L over the test set: {mean_Lip:.2f}")
    print(f"Mean LPIPS over the test set: {np.mean(lpips_vals):.4f}")
    return mean_psnr, x_out, y_out, recon_out
