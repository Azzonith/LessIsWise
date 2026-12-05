"""One GPU kernel for Flash v1.3's packed, isolated depthwise convolution."""

import torch
import triton
import triton.language as tl


@triton.jit
def _isolated_conv(
    values,
    weights,
    predecessors,
    output,
    value_scales,
    weight_scales,
    channels: tl.constexpr,
    tokens,
    taps: tl.constexpr,
    value_channel_stride,
    value_token_stride,
    weight_channel_stride,
    weight_tap_stride,
    predecessor_tap_stride,
    predecessor_token_stride,
    output_channel_stride,
    output_token_stride,
    block_channels: tl.constexpr,
    block_tokens: tl.constexpr,
    scaled: tl.constexpr,
):
    channel = tl.program_id(0) * block_channels + tl.arange(0, block_channels)
    token = tl.program_id(1) * block_tokens + tl.arange(0, block_tokens)
    valid = (token[:, None] < tokens) & (channel[None, :] < channels)
    value_base = values + channel[None, :] * value_channel_stride
    weight_base = weights + channel * weight_channel_stride

    current = tl.load(value_base + token[:, None] * value_token_stride, valid, 0.0).to(tl.float32)
    if scaled:
        current *= tl.load(value_scales + token, token < tokens, 0)[:, None]
    weight = tl.load(weight_base + (taps - 1) * weight_tap_stride, channel < channels, 0.0)
    total = current * weight[None, :].to(tl.float32)
    for shift in tl.static_range(1, taps):
        previous = tl.load(
            predecessors + (shift - 1) * predecessor_tap_stride + token * predecessor_token_stride,
            token < tokens,
            -1,
        ).to(tl.int32)
        sample = tl.load(
            value_base + previous[:, None] * value_token_stride,
            valid & (previous[:, None] >= 0),
            0.0,
        ).to(tl.float32)
        if scaled:
            scale = tl.load(value_scales + previous, (token < tokens) & (previous >= 0), 0)
            sample *= scale[:, None]
        weight = tl.load(
            weight_base + (taps - 1 - shift) * weight_tap_stride, channel < channels, 0.0
        )
        total += sample * weight[None, :].to(tl.float32)

    if scaled:
        total *= tl.load(weight_scales + channel, channel < channels, 0)[None, :]
    offsets = token[:, None] * output_token_stride + channel[None, :] * output_channel_stride
    tl.store(output + offsets, total, valid)


def isolated_depthwise_conv(
    values: torch.Tensor,
    weights: torch.Tensor,
    predecessors: torch.Tensor,
    *,
    value_scales: torch.Tensor | None = None,
    weight_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate each packed token using its branch's predecessors and FP32 sums."""
    _, channels, tokens = values.shape
    taps = weights.shape[1]
    scaled = value_scales is not None
    output = torch.empty_like(values, dtype=torch.bfloat16 if scaled else values.dtype)
    block_channels, block_tokens = 128, 4
    grid = (triton.cdiv(channels, block_channels), triton.cdiv(tokens, block_tokens))
    _isolated_conv[grid](
        values,
        weights,
        predecessors,
        output,
        value_scales,
        weight_scales,
        channels,
        tokens,
        taps,
        *values.stride()[1:],
        *weights.stride(),
        *predecessors.stride(),
        *output.stride()[1:],
        block_channels,
        block_tokens,
        scaled,
        # Keep the separate multiply and add rounding of Perplexity's eager path.
        enable_fp_fusion=False,
    )
    return output
