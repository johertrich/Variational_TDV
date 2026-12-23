"""Image rendering and metric-file output for evaluation."""

import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch


def output_paths(method_name, method, *, checkpoint=None):
    """Choose image and metrics paths from the evaluation's method and parameters."""
    if checkpoint is not None:
        folder = os.path.splitext(os.path.abspath(checkpoint))[0] + "_evaluation"
        return folder, os.path.join(folder, "metrics.txt")

    base = f"imgs_{method.problem}/{method.dataset}/test"
    tdv_tags = {
        "tdv": "",
        "gstdv_nmapg": "GSTDV_nmAPG_",
        "gstdv_panoc": "GSTDV_PANOC_",
    }
    if method_name in tdv_tags:
        tag = tdv_tags[method_name]
        den_add = ""
        if method.final_denoise != type(method).final_denoise:
            den_add = "_final_denoise" if method.final_denoise else "_no_final_denoise"
        folder = f"{base}/{tag}sigma_{method.sigma}_lmbd_{method.lmbd}{den_add}_scales{method.num_scales}"
        metrics = f"{base}/{tag}metrics{den_add}_scales{method.num_scales}.txt"
        return folder, metrics
    if method_name == "gspnp":
        add = "" if method.final_denoise else "_no_final_denoise"
        return f"{base}/GS_sigma_{method.sigma}_lmbd_{method.lmbd}{add}", f"{base}/GS{add}_metrics.txt"
    if method_name == "dpir":
        return f"{base}/DPIR_sigma_{method.sigma}", f"{base}/DPIR_metrics.txt"
    if method_name in ("ram", "ram2"):
        tag = "RAM2" if method_name == "ram2" else "RAM"
        add = "_finetuned" if getattr(method.args, "finetuned", False) else ""
        return f"{base}/{tag}_sigma_{method.sigma}{add}", f"{base}/{tag}_metrics{add}.txt"
    if method_name == "diffpir":
        return f"{base}/DiffPIR", f"{base}/diffpir_metrics.txt"
    raise ValueError(f"Unknown evaluation method: {method_name}")


def _to_uint8(img):
    arr = (np.clip(img.detach().permute(1, 2, 0).cpu().numpy(), 0, 1) * 255).astype("uint8")
    if arr.shape[-1] == 1:
        arr = arr[:, :, 0]
    return arr


def mri_to_uint8(img):
    """Convert MRI tensor (2-channel complex or 1-channel real) to uint8 2D numpy array for PIL.
    Magnitude is computed for 2-channel complex images, clipped to [0, 1] and scaled to [0, 255].
    """
    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim > 2:
            arr = arr.squeeze()
        return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype("uint8")

    tensor = img.detach().cpu().float()
    while tensor.dim() > 3:
        tensor = tensor[0]

    if tensor.dim() == 3:
        if tensor.shape[0] == 2:
            mag = torch.sqrt(tensor[0:1] ** 2 + tensor[1:2] ** 2).squeeze(0)
        else:
            mag = tensor[0]
    elif tensor.dim() == 2:
        mag = tensor
    else:
        mag = tensor.squeeze()

    arr = (np.clip(mag.numpy(), 0.0, 1.0) * 255.0).round().astype("uint8")
    return arr


def save_comparison_panel(save_path, i, x, recon, y, psnr_value):
    """Save a 3-panel (ground truth / reconstruction / measurements) figure."""
    os.makedirs(save_path, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 6))
    for ax, img, title in zip(
        axes, (x, recon, y), ("ground truth", "reconstruction", "measurements")
    ):
        pixels = img[0].detach().permute(1, 2, 0).cpu().numpy()
        pixels = pixels[:, :, 0] if pixels.shape[-1] == 1 else pixels.clip(0, 1)
        ax.imshow(pixels, cmap="gray" if pixels.ndim == 2 else None)
        ax.axis("off")
        ax.set_title(title)
    fig.suptitle(f"IDX={i} | PSNR {np.round(psnr_value, 3)}")
    plt.savefig(os.path.join(save_path, f"imgs_{i}.png"))
    plt.close()


def save_image_files(folder, index, images, *, mri=False):
    """Save named images as <name><index>.png, skipping entries whose value is None."""
    os.makedirs(folder, exist_ok=True)
    for name, img in images.items():
        if img is None:
            continue
        pixels = mri_to_uint8(img) if mri else _to_uint8(img[0])
        Image.fromarray(pixels).save(os.path.join(folder, f"{name}{index}.png"))


def write_metrics(
    path,
    metrics,
    *,
    columns=None,
    summaries=None,
    metadata=(),
    precision=None,
):
    """Write named metric columns, mean summaries, and grouped metadata.

    None-valued metrics and metadata are omitted. ``columns`` and ``summaries``
    select names from ``metrics`` in file order. Selected columns must have equal
    lengths. Full-precision summaries retain
    the standard format, including empty means and no final newline. Explicit
    ``precision`` formats nonempty means and writes newline-terminated footers.
    """
    metrics = {name: values for name, values in metrics.items() if values is not None}
    columns = metrics if columns is None else columns
    summaries = metrics if summaries is None else summaries
    values = [metrics[name] for name in columns if name in metrics]
    if len({len(column) for column in values}) > 1:
        raise ValueError("Metric columns must have equal lengths")
    rows = zip(*values)
    lines = [" ".join(str(value) for value in row) + "\n" for row in rows]

    footer = []
    for name in summaries:
        if name not in metrics:
            continue
        values = metrics[name]
        if precision is not None and len(values) == 0:
            continue
        mean = np.mean(values)
        value = str(mean) if precision is None else f"{mean:.{precision}f}"
        footer.append(f"mean {name}: {value}")
        if name == "time" and len(values) > 0:
            std = np.std(values)
            std_str = str(std) if precision is None else f"{std:.{precision}f}"
            footer.append(f"std {name}: {std_str}")

    for group in metadata:
        fields = []
        for name, value in group.items():
            if value is None:
                continue
            if isinstance(value, dict):
                value = ", ".join(f"{key}: {item}" for key, item in value.items())
            fields.append(f"{name}: {value}")
        if fields:
            footer.append(", ".join(fields))

    if precision is None:
        lines.append("\n".join(footer))
    else:
        lines.extend(line + "\n" for line in footer)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(lines)
