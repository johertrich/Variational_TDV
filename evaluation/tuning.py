"""Validation-batch preparation and parameter searches for evaluation."""

import math
from itertools import product
import torch
from torch.utils.data import DataLoader

from .utils import crop_to_factor, seed_worker, set_seed


def make_val_batch(
    val_dataset,
    physics,
    device,
    problem=None,
    base_seed=0,
    *,
    batch_size=None,
    num_workers=None,
    measure=None,
):
    """One batch (x, y) used for hyper-parameter tuning: the whole validation set if its
    images share a shape, otherwise its first image. Batch size, worker count and
    ``measure(x)`` can override these defaults; ``base_seed=None`` keeps the current RNG.
    """
    loader_generator = None
    if base_seed is not None:
        set_seed(base_seed)
        loader_generator = torch.Generator().manual_seed(base_seed)

    if batch_size is None:
        first_shape = tuple(val_dataset[0].shape)
        same_shapes = all(
            tuple(val_dataset[i].shape) == first_shape for i in range(len(val_dataset))
        )
        batch_size = len(val_dataset) if same_shapes else 1
    loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=(
            (8 if batch_size > 1 else 0) if num_workers is None else num_workers
        ),
        worker_init_fn=seed_worker if base_seed is not None else None,
        generator=loader_generator,
    )
    x = next(iter(loader)).to(torch.float32).to(device)
    if problem is not None:
        x = crop_to_factor(x, problem)
    y = physics(x) if measure is None else measure(x)
    return x, y


def adaptive_grid_search(
    test,
    param1_init,
    param2_init=None,
    return_score=False,
    gamma=4.0,
    tol=0,
):
    """Maximize a scalar score over one or two parameters on a multiplicative grid.

    ``return_score`` appends the best score to the returned parameters. With
    ``gamma <= 1.05``, evaluate only the initial parameters.
    """
    best_params = (
        (float(param1_init),)
        if param2_init is None
        else (float(param1_init), float(param2_init))
    )
    scores = {}
    best_score = -float("inf")

    while not scores or gamma > 1.05:
        neighbours = (
            [[p / gamma, p, p * gamma] for p in best_params]
            if gamma > 1.05
            else ([[p] for p in best_params])
        )
        for params in product(*neighbours):
            if any(
                sum(abs(q - p) / p for p, q in zip(params, known)) < 1e-2
                for known in scores
            ):
                continue

            scores[params] = float(test(*params))
            labels = ", ".join(f"Param{i + 1}: {p:.6f}" for i, p in enumerate(params))
            print(f"{labels}, score: {scores[params]:.2E}")

        score = max(scores.values())
        if score > best_score + tol:
            best_score = score
            best_params = max(scores, key=scores.get)
        else:
            gamma = math.sqrt(gamma)
            if gamma > 1.05:
                print("New gamma:", gamma)

    result = best_params + (best_score,) if return_score else best_params
    return result[0] if len(result) == 1 else result


def compass_search(
    test,
    param1_init,
    param2_init,
    gamma=4.0,
    tol=1e-3,
    max_param1=float("inf"),
    margin=0.05,
):
    """Maximize ``test(param1, param2)`` on a multiplicative grid. Each round evaluates the
    four axis neighbours at factor ``gamma``, and a corner unless both of its adjacent axis
    neighbours are worse than the centre by more than ``margin`` (evaluation noise); then it
    moves to the best point, or refines gamma -> sqrt(gamma) until gamma <= 1.05."""
    scores = {}

    def evaluate(p1, p2):
        p1 = min(p1, max_param1)
        for (q1, q2), v in scores.items():
            if abs(q1 - p1) / p1 + abs(q2 - p2) / p2 < 1e-2:
                return v
        scores[(p1, p2)] = float(test(p1, p2))
        return scores[(p1, p2)]

    best1, best2 = min(float(param1_init), max_param1), float(param2_init)
    best_score = evaluate(best1, best2)
    while gamma > 1.05:
        axis1 = {s: evaluate(best1 * gamma**s, best2) for s in (-1, 1)}
        axis2 = {s: evaluate(best1, best2 * gamma**s) for s in (-1, 1)}
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                if max(axis1[s1], axis2[s2]) >= best_score - margin:
                    evaluate(best1 * gamma**s1, best2 * gamma**s2)
        best = max(scores, key=scores.get)
        if scores[best] > best_score + tol:
            (best1, best2), best_score = best, scores[best]
        else:
            gamma = math.sqrt(gamma)
            print("New gamma:", gamma)
    return best1, best2


def grid_search_2d(
    eval_prior,
    param1_init,
    param2_init,
    max_param1=float("inf"),
    min_param2=0.0,
    tol=1e-3,
    coupling=0,
):
    """Compass search over (param1, param2 * param1**coupling); coupling=2 follows the
    (sigma, lambda * sigma^2) ridge of variational tuning.

    ``eval_prior(p1, p2)`` returns a scalar to maximize (e.g. PSNR); p2 >= min_param2.
    """
    evals = {}

    def test(p1, q):
        p2 = max(q / p1**coupling, min_param2)
        if (p1, p2) not in evals:
            evals[(p1, p2)] = eval_prior(p1, p2)
        return evals[(p1, p2)]

    p1, q = compass_search(
        test,
        param1_init,
        param2_init * param1_init**coupling,
        tol=tol,
        max_param1=max_param1,
    )
    return p1, max(q / p1**coupling, min_param2)
