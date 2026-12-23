"""Model checkpoint loading."""

import math
from pathlib import Path

import torch


def load_tdv_weights(weights_path, device):
    """Load TDV weights from the unified envelope or a legacy raw state dict."""
    loaded = torch.load(weights_path, map_location=device, weights_only=True)
    weights = loaded.get("weights", loaded) if isinstance(loaded, dict) else loaded
    return weights, loaded


def validate_result(result, args, *, prepared=True):
    """Validate checkpoint identity and reconstruction settings."""
    if not isinstance(result, dict):
        raise ValueError("Checkpoint must contain model weights or reconstruction parameters")
    has_parameters = prepared or bool(result.keys() & {"sigma", "lmbd", "sigma_den"})
    if not prepared and "weights" not in result and not has_parameters:
        raise ValueError("Checkpoint must contain model weights or reconstruction parameters")
    if (result.get("finetuned") or getattr(args, "finetuned", False)) and "weights" not in result:
        raise ValueError("Finetuned checkpoints must contain their saved weights")
    for name in ("method", "problem", "dataset", "num_scales"):
        if name in result and result[name] != getattr(args, name):
            raise ValueError(f"Checkpoint {name}={result[name]!r} does not match {getattr(args, name)!r}")
    tdv = args.method == "tdv" or args.method.startswith("gstdv")
    two_parameters = tdv or args.method in ("gspnp", "diffpir")
    final_denoise = getattr(args, "final_denoise", None)
    if final_denoise is None:
        final_denoise = result.get("final_denoise", args.method.startswith("gstdv"))
    required = {"sigma"} if has_parameters else set()
    if required and two_parameters:
        required.add("lmbd")
    if required and tdv and final_denoise:
        required.add("sigma_den")
    missing = sorted(name for name in required if result.get(name) is None)
    if missing:
        raise ValueError(f"Missing saved parameters {', '.join(missing)}; run tune_inverse_problems.py first")
    positive = {"sigma", "sigma_den"}
    if two_parameters and args.method != "tdv":
        positive.add("lmbd")
    numeric = ("sigma", "lmbd", "sigma_den", "physics_noise_sigma")
    if args.problem == "CT_LogPoisson" and args.method in ("ram", "ram2"):
        numeric += ("gain",)
    for name in numeric:
        value = result.get(name)
        if value is None:
            continue
        number = float(value)
        if not math.isfinite(number) or number < 0 or (name in positive and number == 0):
            raise ValueError(f"Invalid checkpoint parameter {name}: {value}")
    return result


def load_result(path, args, device, *, prepared=True):
    """Load a prepared result, or allow raw model weights when starting tuning."""
    result = torch.load(path, map_location=device, weights_only=True)
    if isinstance(result, dict) and not result.keys() & {"sigma", "lmbd", "sigma_den"}:
        if all(isinstance(value, torch.Tensor) for value in result.values()):
            result = {"weights": result}
    return validate_result(result, args, prepared=prepared)


def save_result(path, method, *, tuning, weights=None, finetuned=False):
    result = {
        "method": method.args.method, "problem": method.problem, "dataset": method.dataset,
        "num_scales": method.num_scales, "model_type": method.model_type,
        "final_denoise": method.final_denoise, "tuning": tuning,
        "sigma": method.sigma, "lmbd": method.lmbd,
        "sigma_den": getattr(method, "sigma_den", None), "val_psnr": method.val_psnr,
        "physics_noise_sigma": method.measurement_sigma,
        "finetuned": finetuned,
    }
    if method.problem == "CT_LogPoisson" and method.args.method in ("ram", "ram2") and method.gain is not None:
        result["gain"] = method.gain
    if getattr(method.args, "num_val", None) is not None:
        # Validation-size ablations: record which validation slices the parameters were tuned on.
        result["val_indices"] = [int(i) for i in getattr(method, "_validation_indices", [])]
    if weights is not None:
        result["weights"] = weights
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return str(path)
