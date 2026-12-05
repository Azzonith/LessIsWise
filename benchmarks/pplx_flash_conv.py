"""Experimental FP8 quantization for Flash's isolated convolution."""

import torch
import triton
import triton.language as tl

from lessiswise.providers._flash_conv import isolated_depthwise_conv


@triton.jit
def _quantize_tokens(
    values,
    quantized,
    scales,
    channels: tl.constexpr,
    value_channel_stride,
    value_token_stride,
    quantized_channel_stride,
    quantized_token_stride,
    block_channels: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.arange(0, block_channels)
    offsets = token * value_token_stride + channel * value_channel_stride
    sample = tl.load(values + offsets, channel < channels, 0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(sample), axis=0), 1e-12) / 448.0
    rounded = (sample / scale).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    offsets = token * quantized_token_stride + channel * quantized_channel_stride
    tl.store(quantized + offsets, rounded, channel < channels)
    tl.store(scales + token, scale)


class FP8DepthwiseConv:
    """Cache FP8 weights per frozen layer and scale input activations per token."""

    def __init__(self) -> None:
        self.weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(
        self, values: torch.Tensor, weights: torch.Tensor, predecessors: torch.Tensor
    ) -> torch.Tensor:
        key = weights.data_ptr()
        if key not in self.weights:
            weight_values = weights.float()
            scales = weight_values.abs().amax(dim=1).clamp(min=1e-12) / 448.0
            self.weights[key] = (
                (weight_values / scales[:, None]).to(torch.float8_e4m3fn),
                scales,
            )
        quantized_weights, weight_scales = self.weights[key]
        _, channels, tokens = values.shape
        quantized_values = torch.empty_like(values, dtype=torch.float8_e4m3fn)
        value_scales = torch.empty(tokens, dtype=torch.float32, device=values.device)
        _quantize_tokens[(tokens,)](
            values,
            quantized_values,
            value_scales,
            channels,
            *values.stride()[1:],
            *quantized_values.stride()[1:],
            triton.next_power_of_2(channels),
        )
        return isolated_depthwise_conv(
            quantized_values,
            quantized_weights,
            predecessors,
            value_scales=value_scales,
            weight_scales=weight_scales,
        )
