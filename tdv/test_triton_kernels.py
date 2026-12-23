"""Numerical and layout contracts of the direct FP32 convolution kernels."""
import unittest

import torch
import torch.nn.functional as F

from . import triton_conv as tc


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class DirectKernelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.tf32 = tc.tf32
        tc.tf32 = False

    def tearDown(self):
        tc.tf32 = self.tf32

    def check_convolution(self, x, ci, co, transposed=False, padding=1, k=3, stride=1):
        weight_shape = (ci, co, k, k) if transposed else (co, ci, k, k)
        w = (torch.randn(weight_shape, device='cuda') / (k * ci**0.5)).requires_grad_()
        x = x.detach().requires_grad_()
        scale = (torch.rand(x.shape[0], co, device='cuda') + .5).requires_grad_()
        xd, wd, sd = (t.detach().double().requires_grad_() for t in (x, w, scale))
        operation = F.conv_transpose2d if transposed else F.conv2d
        reference = operation(xd, wd, padding=padding, stride=stride) * sd[:, :, None, None]
        wf, wt = tc.prepare(w), tc.prepare(w, True, padding=padding, stride=stride)
        actual = tc.conv(x, wt if transposed else wf, padding=padding, stride=stride, transposed=transposed,
                         output_size=reference.shape[-2:], scale_out=scale, partner=wf if transposed else wt,
                         input_precision='ieee')
        q = torch.randn_like(actual)
        expected_grads = torch.autograd.grad((reference * q.double()).sum(), (xd, wd, sd))
        actual_grads = torch.autograd.grad((actual * q).sum(), (x, w, scale))
        for a, b in zip((actual,) + actual_grads, (reference,) + expected_grads):
            relative = ((a.double() - b).norm() / b.norm().clamp_min(1e-30)).item()
            self.assertLess(relative, 3e-6)

    def test_values_and_gradients_against_float64(self):
        for ci, co, transposed, padding, k in (
            (1, 1, False, 1, 3), (1, 1, True, 0, 3),
            (1, 17, False, 1, 3), (1, 41, False, 1, 3),
            (3, 23, False, 0, 3), (23, 3, False, 2, 3), (137, 4, False, 1, 3),
            (17, 1, True, 1, 3), (4, 7, True, 0, 3), (3, 1, False, 2, 5),
            (1, 9, True, 2, 5), (5, 17, False, 1, 3),
        ):
            with self.subTest(ci=ci, co=co, transposed=transposed, padding=padding, k=k):
                self.check_convolution(torch.rand(2, ci, 13, 15, device='cuda'), ci, co, transposed, padding, k)

    def test_strided_inputs_and_backward(self):
        base = torch.rand(2, 3, 17, 19, device='cuda')
        images = (base, base.contiguous(memory_format=torch.channels_last), base[:, :, 1::2, 2::2],
                  torch.rand(1, 1, 11, 13, device='cuda').expand(2, 3, -1, -1))
        for i, x in enumerate(images):
            with self.subTest(layout=i):
                self.check_convolution(x, 3, 17)

    def test_scalar_weight_gradients_with_multiple_pixel_chunks(self):
        for ci, co in ((1, 17), (17, 1), (41, 1)):
            with self.subTest(ci=ci, co=co):
                self.check_convolution(torch.rand(2, ci, 65, 67, device='cuda'), ci, co)

    def test_strided_values_and_gradients_against_float64(self):
        for ci, co, stride, transposed, padding, k in (
            (17, 41, 2, False, 1, 3), (40, 60, 2, False, 0, 3),
            (5, 19, 3, False, 2, 5), (32, 17, 2, True, 1, 3),
        ):
            with self.subTest(ci=ci, co=co, stride=stride, transposed=transposed, k=k):
                self.check_convolution(torch.rand(2, ci, 97, 99, device='cuda'), ci, co,
                                       transposed, padding, k, stride)

    def test_new_image_dimensions_reuse_compiled_kernels(self):
        for ci, co, kernel in ((3, 17, tc._small_input_kernel), (23, 37, tc._conv_kernel)):
            w = tc.prepare(torch.randn(co, ci, 3, 3, device='cuda'))
            counts = []
            with torch.no_grad():
                for h, width in ((67, 59), (69, 61)):
                    x = torch.rand(1, ci, h, width, device='cuda')
                    tc.conv(x, w, padding=1, input_precision='ieee')
                    counts.append(len(kernel.device_caches[torch.cuda.current_device()][0]))
            self.assertEqual(counts[0], counts[1])

    def test_residual_gradients_with_shared_branch_history(self):
        for scaled in (False, True):
            with self.subTest(scaled=scaled):
                x = torch.randn(2, 7, 13, 15, device='cuda', requires_grad=True)
                w = (torch.randn(7, 7, 3, 3, device='cuda') / 8).requires_grad_()
                xd, wd = (t.detach().double().requires_grad_() for t in (x, w))
                scale = torch.rand(2, 7, device='cuda') if scaled else None
                actual = tc.conv(x, tc.prepare(w), padding=1, scale_out=scale, epilogue='residual',
                                 aux=.7 * x, partner=tc.prepare(w, True, padding=1), input_precision='ieee')
                reference = F.conv2d(xd, wd, padding=1)
                if scaled:
                    reference = reference * scale.double()[:, :, None, None]
                reference = reference + .7 * xd
                q = torch.randn_like(actual)
                actual_grads = torch.autograd.grad((actual * q).sum(), (x, w))
                expected_grads = torch.autograd.grad((reference * q.double()).sum(), (xd, wd))
                for a, b in zip(actual_grads, expected_grads):
                    self.assertLess(((a.double() - b).norm() / b.norm()).item(), 3e-6)


if __name__ == '__main__':
    unittest.main()
