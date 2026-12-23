"""Precision is selected per HVP; detached iteration cannot lower solver/backward precision."""
import unittest

import torch

from . import TDV, triton_conv, triton_tdv
from evaluation.complex_models import ComplexTDVWrapper
from training_methods.utils.power_iteration import hessian_norm_squared


class PowerPrecisionTest(unittest.TestCase):
    def test_only_direction_search_uses_requested_precision(self):
        class Regularizer:
            def __init__(self):
                self.scale = torch.tensor(1.1, requires_grad=True)
                self.calls = []

            def hvp(self, x, sigma, v, ctx=None, *, input_precision="ieee"):
                self.calls.append((input_precision, torch.is_grad_enabled()))
                return self.scale * v, {}

        regularizer = Regularizer()
        norm, direction = hessian_norm_squared(torch.ones(2, 1, 5, 7), regularizer, 0.1,
                                              M=3, hvp_precision="tf32")
        self.assertTrue(all(call == ("tf32", False) for call in regularizer.calls[:-1]))
        self.assertEqual(regularizer.calls[-1], ("ieee", True))
        self.assertFalse(direction.requires_grad)
        torch.testing.assert_close(torch.autograd.grad(norm.sum(), regularizer.scale)[0], torch.tensor(4.4))

    def test_default_accepts_generic_hvp_without_precision_keyword(self):
        class Regularizer:
            def hvp(self, x, sigma, v, ctx=None):
                return 2 * v, {}

        norm, _ = hessian_norm_squared(torch.ones(2, 1, 5, 7), Regularizer(), 0.1, M=3)
        torch.testing.assert_close(norm, torch.full((2,), 4.0))

    def test_complex_wrapper_forwards_precision_to_both_components(self):
        class Regularizer:
            def __init__(self):
                self.calls = []

            def hvp(self, x, sigma, v, ctx=None, *, input_precision="ieee"):
                self.calls.append((input_precision, torch.is_grad_enabled()))
                return 2 * v, {}

        base = Regularizer()
        norm, _ = hessian_norm_squared(torch.ones(2, 2, 5, 7), ComplexTDVWrapper(base), 0.1,
                                      M=3, hvp_precision="tf32")
        self.assertTrue(all(call == ("tf32", False) for call in base.calls[:-2]))
        self.assertEqual(base.calls[-2:], [("ieee", True), ("ieee", True)])
        torch.testing.assert_close(norm, torch.full((2,), 4.0))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Triton precision checks")
class TritonPrecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.manual_seed(0)
        cls.model = TDV(in_channels=2, num_features=8, multiplier=1.5, num_mb=1, num_scales=2,
                        mlp_hidden=8, mlp_n_freq=3, backend="triton").cuda()
        cls.x = torch.rand(2, 2, 17, 19, device="cuda")
        cls.v = torch.randn_like(cls.x)
        cls.sigma = torch.tensor([3., 25.], device="cuda") / 255

    def setUp(self):
        self.previous = triton_conv.tf32
        triton_conv.tf32 = False

    def tearDown(self):
        triton_conv.tf32 = self.previous

    def test_default_hvp_is_independent_of_grad_mode(self):
        enabled = self.model.hvp(self.x, self.sigma, self.v)[0].detach()
        with torch.no_grad():
            disabled = self.model.hvp(self.x, self.sigma, self.v)[0]
        torch.testing.assert_close(disabled, enabled, rtol=0, atol=0)

    def test_explicit_precision_preserves_setup_and_global_default(self):
        with torch.no_grad():
            setup = triton_tdv.hvp_setup(self.model, self.x, self.sigma)
            expected = triton_tdv.hvp_apply(self.v, setup)
            triton_tdv.hvp_apply(self.v, setup, input_precision="tf32")
            self.assertFalse(triton_conv.tf32)
            torch.testing.assert_close(triton_tdv.hvp_apply(self.v, setup), expected, rtol=0, atol=0)
            # An experimental global flag cannot lower a default HVP or its setup.
            triton_conv.tf32 = True
            actual, context = self.model.hvp(self.x, self.sigma, self.v)
            self.assertTrue(triton_conv.tf32)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(context['grad'], setup['grad'], rtol=0, atol=0)

    def test_backward_keeps_forward_precision(self):
        x = torch.randn(2, 7, 9, 11, device="cuda", requires_grad=True)
        w = torch.randn(13, 7, 3, 3, device="cuda", requires_grad=True)

        def forward():
            return triton_conv.conv(x, triton_conv.prepare(w), padding=1,
                                    partner=triton_conv.prepare(w, True, padding=1), input_precision="ieee")

        reference = torch.autograd.grad(forward().square().sum(), (x, w))
        loss = forward().square().sum()
        triton_conv.tf32 = True
        actual = torch.autograd.grad(loss, (x, w))
        for a, b in zip(actual, reference):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_invalid_precision_is_rejected(self):
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "input_precision"):
            self.model.hvp(self.x, self.sigma, self.v, input_precision="fp16")


if __name__ == "__main__":
    unittest.main()
