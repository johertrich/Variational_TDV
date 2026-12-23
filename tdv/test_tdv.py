import os
import sys
import time
import unittest
from pathlib import Path

import torch

from evaluation.utils import configure_backend

from .model import TDV


class GradientTest(unittest.TestCase):
    # fp32 on GPU, to match production: the operator's high-σ behaviour (and,
    # historically, the compiled-HVP miscompile) only surfaces in single precision on a
    # trained model, so the suite loads the color bilevel checkpoint and samples σ over
    # its full range.
    DTYPE = torch.float32
    RTOL = 2e-3  # fp32 noise floor for the HVP forward and the gradients through it
    REUSE_ATOL = 1e-5  # reusing a fixed ctx across v must be near-exact

    def setUp(self):
        configure_backend("tf32")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.x = torch.rand((16, 1, 128, 128), dtype=self.DTYPE, device=self.device)
        self.v = torch.randn_like(self.x)
        self.sigma = (
            1 + 39 * torch.rand(16, dtype=self.DTYPE, device=self.device)
        ) / 255
        config = dict(
            in_channels=1,
            num_features=32,
            multiplier=1.5,
            num_mb=3,
            num_scales=3,
            mlp_hidden=64,
            mlp_n_freq=8,
            sigma_min=1 / 255,
            sigma_max=40 / 255,
            zero_mean=True,
            normalize_filters=False,
        )
        self.R = TDV(**config).to(device=self.device, dtype=self.DTYPE)
        ckpt = (
            Path(__file__).resolve().parents[1]
            / "weights"
            / "score_for_Denoising"
            / f"tdv_gray_{config['num_scales']}_scales.pt"
        )
        checkpoint = torch.load(ckpt, map_location=self.device, weights_only=True)
        weights = checkpoint.get("weights", checkpoint)
        self.R.load_state_dict(weights)

    def _autograd_hvp(self, x, sigma, v, create_graph=False):
        # Reference HVP: double-backward through the eager gradient.
        xg = x.clone().requires_grad_(True)
        grad = self.R.grad(xg, sigma=sigma)
        return torch.autograd.grad(grad, xg, grad_outputs=v, create_graph=create_graph)[
            0
        ]

    def _time_peak(self, fn, reset_peak=True):
        # Run fn once; return (out, elapsed_s, peak_gb). On CUDA, syncs around the
        # call and reports peak allocation; peak is 0.0 on CPU. reset_peak=False
        # leaves the peak counter running so a sequence of calls reports one
        # combined high-water mark (used by the amortized benchmark).
        cuda = self.device == "cuda"
        if cuda:
            torch.cuda.synchronize()
            if reset_peak:
                torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = fn()
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1024**3 if cuda else 0.0
        return out, elapsed, peak

    @staticmethod
    def _rel_err(approx, ref):
        # ‖approx - ref‖ / ‖ref‖, over a single tensor or a list of them (param pytree).
        if torch.is_tensor(ref):
            approx, ref = (approx,), (ref,)
        num = sum(((a - b) ** 2).sum() for a, b in zip(approx, ref)).sqrt()
        den = sum((b**2).sum() for b in ref).sqrt().clamp_min(1e-12)
        return (num / den).item()

    def test_tdv_gradient(self):
        # Hand-derived grad (the _transformation_T adjoint) vs autograd of the energy.
        # These run independent kernels — the hand-coded transpose-conv backward vs
        # cuDNN's conv-backward, so  force true fp32 for testing.
        x, sigma, R = self.x, self.sigma, self.R
        configure_backend("ieee")
        xg = x.clone().requires_grad_(True)
        g_auto = torch.autograd.grad(R(xg, sigma=sigma).sum(), xg)[0]
        g_man = R.grad(x, sigma=sigma)
        rel = self._rel_err(g_man, g_auto)
        print(f"grad rel err: {rel:.3e}")
        self.assertLess(rel, self.RTOL)

    def test_tdv_hvp(self):
        # Eager HVP forward vs autograd across the trained σ range, plus exact ctx
        # cache reuse.
        x, v, R = self.x, self.v, self.R
        for s in (4.0, 12.0, 25.0, 37.0):
            sigma = torch.full_like(self.sigma, s / 255)
            ref = self._autograd_hvp(x, sigma, v)
            hvp, ctx = R.hvp(x, sigma, v)
            hvp_reuse, _ = R.hvp(x, sigma, v, ctx=ctx)
            rel = self._rel_err(hvp, ref)
            reuse = (hvp - hvp_reuse).abs().max().item()
            rel_g = self._rel_err(
                ctx["grad"], R.grad(x, sigma=sigma)
            )
            print(
                f"σ={s:4.1f}/255  rel err: {rel:.3e}  cache-reuse err: {reuse:.3e}"
                f"  ctx-grad rel err: {rel_g:.3e}"
            )
            self.assertLess(rel, self.RTOL)
            self.assertLessEqual(reuse, self.REUSE_ATOL)
            self.assertLess(rel_g, self.RTOL)

    def test_tdv_hvp_symmetry(self):
        # The Hessian is self-adjoint: ⟨u, H w⟩ == ⟨w, H u⟩. Average several pairs,
        # normalized by ‖u‖‖Hw‖ — a single ⟨u,Hw⟩ is  ~0 for independent draws.
        x, sigma, R = self.x, self.sigma, self.R
        with torch.no_grad():  # forward-only; don't retain HVP graphs
            _, ctx = R.hvp(x, sigma, self.v)
            vals = []
            for _ in range(8):
                u, w = torch.randn_like(x), torch.randn_like(x)
                Hw, Hu = R.hvp(x, sigma, w, ctx=ctx)[0], R.hvp(x, sigma, u, ctx=ctx)[0]
                skew = ((u * Hw).sum() - (w * Hu).sum()).abs()
                vals.append(skew / (u.norm() * Hw.norm()).clamp_min(1e-12))
            rel = torch.stack(vals).mean().item()
        print(f"symmetry rel skew: {rel:.3e}")
        self.assertLess(rel, self.RTOL)

    def test_tdv_hvp_param_grad(self):
        # The hes penalty backprops ∂/∂θ‖H·v‖² *through* the HVP. Check that gradient,
        # not just the forward H·v, matches autograd; report wall time and peak memory
        # of the full forward + double-backward for both paths.
        x, v, sigma = self.x, self.v, self.sigma
        params = [p for p in self.R.parameters() if p.requires_grad]

        def param_grad(hvp):  # ∂/∂θ ‖H·v‖², timed end to end
            return self._time_peak(
                lambda: torch.autograd.grad((hvp() ** 2).sum(), params)
            )

        g_ref, t_ref, p_ref = param_grad(
            lambda: self._autograd_hvp(x, sigma, v, create_graph=True)
        )
        g_man, t_man, p_man = param_grad(lambda: self.R.hvp(x, sigma, v)[0])
        rel = self._rel_err(g_man, g_ref)
        print(f"penalty param-grad rel err: {rel:.3e}")
        for name, t, p in (("autograd", t_ref, p_ref), ("manual", t_man, p_man)):
            print(f"{name:11s} param-grad {t * 1e3:8.2f} ms  peak {p:6.2f} GB")
        self.assertLess(rel, self.RTOL)

    def test_benchmark_amortized_hvp(self):
        # Amortized HVP cost: pay setup once, then K applies (the power-iteration /
        # minres inner solve). Compare the manual ctx-reuse path against autograd
        # create_graph + retain_graph on peak memory and wall time. CUDA only, since
        # the comparison that matters is the double-backward graph's memory.
        if self.device != "cuda":
            self.skipTest("amortized benchmark needs CUDA memory stats")
        x, R, v = self.x, self.R, self.v
        sigma = torch.full_like(self.sigma, 25.0 / 255)
        K = 20

        def run(name, setup, apply, grad_mode):
            # Guarded: a leg that OOMs (autograd retains the full double-backward
            # graph) must not blank the other rows.
            try:
                with torch.set_grad_enabled(grad_mode):
                    ctx = setup()  # untimed warmup: lazy alloc / autotune
                    apply(ctx, v)
                    # Time setup (resets peak), then the K applies without resetting,
                    # so peak is the combined setup+apply high-water mark.
                    ctx, t_setup, _ = self._time_peak(setup)

                    def apply_K():
                        for _ in range(K):
                            out = apply(ctx, v)
                        return out

                    out, t_apply, peak = self._time_peak(apply_K, reset_peak=False)
                    t_apply /= K
                    del ctx, out
                print(
                    f"{name:11s} setup {t_setup * 1e3:8.1f} ms  "
                    f"apply {t_apply * 1e3:7.2f} ms/v  peak {peak:6.2f} GB"
                )
            except torch.cuda.OutOfMemoryError:
                print(f"{name:11s} OOM (graph too large to amortize)")
            finally:
                torch.cuda.empty_cache()

        run(
            "manual",
            lambda: R.hvp(x, sigma, v)[1],
            lambda ctx, vv: R.hvp(x, sigma, vv, ctx=ctx)[0],
            grad_mode=False,
        )

        def autograd_setup():
            xg = x.clone().requires_grad_(True)
            return xg, R.grad(xg, sigma=sigma)

        run(
            "autograd",
            autograd_setup,
            lambda c, vv: torch.autograd.grad(c[1], c[0], vv, retain_graph=True)[0],
            grad_mode=True,
        )


if __name__ == "__main__":
    # exit=False so we can tear down before exiting. torch.compile leaves inductor
    # worker threads/subprocesses that wedge a normal interpreter shutdown — sys.exit
    # joins non-daemon threads and runs atexit/CUDA teardown, any of which can hang.
    # Best-effort graceful worker shutdown, then os._exit so teardown can't block.
    result = unittest.main(exit=False).result
    try:
        import torch._inductor.async_compile as _ac

        _ac.shutdown_compile_workers()
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if result.wasSuccessful() else 1)
