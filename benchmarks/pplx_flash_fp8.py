"""Per-tensor FP8 linear layers for the Flash ROCm comparison."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize(values, scale, output, count, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    sample = tl.load(values + offsets, offsets < count, 0.0).to(tl.float32)
    quantized = (sample / tl.load(scale)).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(output + offsets, quantized, offsets < count)


def tensor_scale(values: torch.Tensor) -> torch.Tensor:
    low, high = torch.aminmax(values)
    return torch.maximum(low.abs(), high.abs()).float().clamp_min(1e-12).reshape(1) / 448.0


class TensorFP8Linear(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.detach()
        scale = tensor_scale(weight)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("weight", (weight.float() / scale).to(torch.float8_e4m3fn))
        self.bias = linear.bias
        self.out_features = linear.out_features

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        flat = value.reshape(-1, value.shape[-1]).contiguous()
        scale = tensor_scale(flat)
        quantized = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
        block = 512
        _quantize[(triton.cdiv(flat.numel(), block),)](flat, scale, quantized, flat.numel(), block)
        output = torch._scaled_mm(
            quantized,
            self.weight.t(),
            scale_a=scale,
            scale_b=self.weight_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
        )
        return output.reshape(*value.shape[:-1], self.out_features)


def enable_tensor_fp8(module: torch.nn.Module) -> None:
    # Match the publisher's selection of large, aligned linear layers.
    for name, child in module.named_children():
        if (
            isinstance(child, torch.nn.Linear)
            and child.in_features % 16 == 0
            and child.out_features % 16 == 0
            and child.out_features >= 256
        ):
            setattr(module, name, TensorFP8Linear(child))
        else:
            enable_tensor_fp8(child)
