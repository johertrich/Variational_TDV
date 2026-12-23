import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
import math

__all__ = ["Conv2d", "ConvScale2d", "ConvScaleTranspose2d"]


class WeightTransform(nn.Module):
    def __init__(self, zero_mean=False, normalize_filters=False):
        super().__init__()
        self.zero_mean = zero_mean
        self.normalize_filters = normalize_filters

    def forward(self, weight):
        if self.zero_mean:
            weight = weight - weight.mean(dim=(2, 3), keepdim=True)
        if self.normalize_filters:
            norm = weight.square().sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
            weight = weight * norm.rsqrt()
        return weight


class BlurTransform(nn.Module):
    def __init__(self, blur_kernel, stride):
        super().__init__()
        iterations = stride // 2
        k = blur_kernel
        for _ in range(iterations - 1):
            k = F.conv2d(k, blur_kernel, padding=4)
        self.register_buffer("blur", k)
        self._conv_padding = 4 * iterations

    def forward(self, weight):
        oc, ic, kh, kw = weight.shape
        blur = self.blur
        if blur.dtype != weight.dtype:
            blur = blur.to(weight.dtype)
        weight = weight.reshape(oc * ic, 1, kh, kw)
        weight = F.conv2d(weight, blur, padding=self._conv_padding)
        return weight.reshape(oc, ic, *weight.shape[2:])


class Conv2d(nn.Conv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        groups=1,
        bias=False,
        zero_mean=False,
        normalize_filters=False,
        pad=True,
    ):
        padding = kernel_size // 2 if pad else 0
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=1,
            groups=groups,
            bias=bias,
        )
        nn.init.normal_(self.weight, 0.0, math.sqrt(1 / (in_channels * kernel_size**2)))
        if zero_mean or normalize_filters:
            parametrize.register_parametrization(
                self, "weight", WeightTransform(zero_mean, normalize_filters)
            )

    # forward is inherited from nn.Conv2d
    def backward(self, x, output_shape=None):
        if output_shape is not None:
            output_padding = (
                output_shape[2] - ((x.shape[2] - 1) * self.stride[0] + 1),
                output_shape[3] - ((x.shape[3] - 1) * self.stride[1] + 1),
            )
        else:
            output_padding = 0
        return F.conv_transpose2d(
            x,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            output_padding,
            self.groups,
            self.dilation,
        )


class ConvScale2d(Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2, **kwargs):
        super().__init__(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, **kwargs
        )
        if self.stride[0] > 1:
            k = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32)
            k = (k[:, None] @ k[None, :]).reshape(1, 1, 5, 5)
            k /= k.sum()
            parametrize.register_parametrization(
                self, "weight", BlurTransform(k, self.stride[0]), unsafe=True
            )
            new_padding = (kernel_size + 4 * (self.stride[0] // 2)) // 2
            self.padding = (new_padding, new_padding)


class ConvScaleTranspose2d(ConvScale2d):
    def forward(self, x, output_shape):
        return super().backward(x, output_shape)

    def backward(self, x):
        return super().forward(x)
