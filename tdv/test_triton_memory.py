"""Contracts for private-buffer reuse and reduced autograd retention."""
import unittest

import torch
import torch.nn.functional as F

from . import TDV, triton_conv as tc, triton_tdv as td


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TritonMemoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)

    def test_curvature_output_can_reuse_auxiliary_buffer(self):
        x = torch.randn(2, 7, 13, 15, device='cuda')
        w = tc.prepare(torch.randn(11, 7, 3, 3, device='cuda') / 8)
        aux = torch.randn(2, 11, 13, 15, device='cuda').contiguous(memory_format=torch.channels_last)
        aux2 = torch.randn_like(aux)
        with torch.no_grad():
            expected = tc.conv(x, w, padding=1, epilogue='gain', aux=aux, aux2=aux2, store3=True,
                               input_precision='ieee')
            actual = tc.conv(x, w, padding=1, epilogue='gain', aux=aux, aux2=aux2, store3=True, out3=aux2,
                             input_precision='ieee')
        self.assertEqual(actual[2].data_ptr(), aux2.data_ptr())
        for a, b in zip(actual, expected):
            if a is not None:
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_autograd_does_not_overwrite_supplied_buffer(self):
        x = torch.randn(2, 7, 13, 15, device='cuda', requires_grad=True)
        w = (torch.randn(11, 7, 3, 3, device='cuda') / 8).requires_grad_()
        aux = torch.randn(2, 11, 13, 15, device='cuda')
        aux2 = torch.randn_like(aux).contiguous(memory_format=torch.channels_last).requires_grad_()
        original = aux2.detach().clone()
        gradients = []
        for buffer in (None, aux2):
            y, _, ct, _ = tc.conv(x, tc.prepare(w), padding=1, epilogue='gain', aux=aux, aux2=aux2,
                                  store3=True, out3=buffer, partner=tc.prepare(w, True, padding=1),
                                  input_precision='ieee')
            self.assertNotEqual(ct.data_ptr(), aux2.data_ptr())
            gradients.append(torch.autograd.grad(y.square().mean() + ct.square().mean(), (x, w, aux2)))
            torch.testing.assert_close(aux2, original, rtol=0, atol=0)
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_input_gradients_with_frozen_weights(self):
        for epilogue in ('none', 'residual', 'swish'):
            with self.subTest(epilogue=epilogue):
                x = torch.randn(2, 7, 13, 15, device='cuda', requires_grad=True)
                w = torch.randn(7, 7, 3, 3, device='cuda') / 8
                xd = x.detach().double().requires_grad_()
                y = tc.conv(x, tc.prepare(w), padding=1, epilogue=epilogue,
                            aux=.7 * x if epilogue == 'residual' else None,
                            partner=tc.prepare(w, True, padding=1), input_precision='ieee')
                ref = F.conv2d(xd, w.double(), padding=1)
                if epilogue == 'residual':
                    ref = ref + .7 * xd
                elif epilogue == 'swish':
                    ref = F.silu(ref)
                q = torch.randn_like(y)
                actual = torch.autograd.grad((y * q).sum(), x)[0]
                expected = torch.autograd.grad((ref * q.double()).sum(), xd)[0]
                self.assertLess(((actual.double() - expected).norm() / expected.norm()).item(), 3e-6)

    def test_only_epilogue_inputs_require_gradients(self):
        x = torch.randn(2, 7, 13, 15, device='cuda')
        w = torch.randn(11, 7, 3, 3, device='cuda') / 8
        scale = torch.rand(2, 11, device='cuda', requires_grad=True)
        vec = torch.rand(1, 11, device='cuda', requires_grad=True)
        sd, vd = (t.detach().double().requires_grad_() for t in (scale, vec))
        y = tc.conv(x, tc.prepare(w), padding=1, scale_out=scale, vec=vec, epilogue='swish',
                    input_precision='ieee')
        raw = F.conv2d(x.double(), w.double(), padding=1) * sd[:, :, None, None]
        reference = F.silu(raw) * vd[:, :, None, None]
        q = torch.randn_like(y)
        actual_grads = torch.autograd.grad((y * q).sum(), (scale, vec))
        expected_grads = torch.autograd.grad((reference * q.double()).sum(), (sd, vd))
        for a, b in zip(actual_grads, expected_grads):
            self.assertLess(((a.double() - b).norm() / b.norm()).item(), 3e-6)

        aux = torch.randn_like(y, requires_grad=True)
        y = tc.conv(x, tc.prepare(w), padding=1, aux=aux, epilogue='residual', input_precision='ieee')
        torch.testing.assert_close(torch.autograd.grad((y * q).sum(), aux)[0], q, rtol=0, atol=0)

    def test_repeated_hvp_preserves_setup_and_inputs(self):
        model = TDV(in_channels=2, num_features=5, multiplier=1.4, num_mb=2, num_scales=3,
                    normalize_filters=True, backend='triton').cuda()
        x = torch.rand(2, 2, 17, 19, device='cuda')
        v = torch.randn_like(x)
        sigma = torch.tensor([3., 29.], device='cuda') / 255

        def tensors(setup):
            return tuple(t for pair in setup['saved'].values() for t in pair if t is not None) + \
                tuple(setup['cts'].values()) + (setup['pdot_scale'], setup['grad'], x, v)

        with torch.no_grad():
            setup = td.hvp_setup(model, x, sigma)
            snapshot = tuple(t.clone() for t in tensors(setup))
            expected = td.hvp_apply(v, setup)
            for precision in ('ieee', 'tf32', 'ieee'):
                td.hvp_apply(v, setup, input_precision=precision)
                td.grad(model, x, sigma)
                for a, b in zip(tensors(setup), snapshot):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(td.hvp_apply(v, setup), expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
