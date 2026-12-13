from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import torch
from peft.tuners.lora import Linear as LoraLinear


def _norm(value: torch.Tensor) -> torch.Tensor:
    dtype = torch.float32 if value.dtype in (torch.float16, torch.bfloat16) else None
    return torch.linalg.vector_norm(value, dtype=dtype)


def _delta_norm(layer: LoraLinear, adapter: str) -> torch.Tensor:
    a = cast(torch.Tensor, layer.lora_A[adapter].weight)
    b = cast(torch.Tensor, layer.lora_B[adapter].weight)
    with torch.autocast(a.device.type, enabled=False):
        if a.dtype in (torch.float16, torch.bfloat16):
            a, b = a.float(), b.float()
        # ||BA||_F² = tr((BᵀB)(AAᵀ)), using only rank-by-rank Gram matrices.
        squared = ((b.T @ b) * (a @ a.T)).sum()
        return squared.clamp_min_(0).sqrt_().mul_(abs(layer.scaling[adapter]))


@dataclass(slots=True)
class _Sample:
    parameter: torch.nn.Parameter
    before: torch.Tensor
    grad_norm: torch.Tensor | None


class ModelStats:
    """Measure trainable parameters and active linear LoRA adapters on device."""

    def __init__(self, model: torch.nn.Module) -> None:
        self._model = model
        self._pending: dict[str, _Sample] | None = None

    def _trainable(self) -> Iterator[tuple[str, torch.nn.Parameter]]:
        for name, parameter in self._model.named_parameters():
            if parameter.requires_grad:
                yield name, parameter

    def _add_lora_norms(self, metrics: dict[str, torch.Tensor]) -> None:
        for name, layer in self._model.named_modules():
            if (
                not isinstance(layer, LoraLinear)
                or layer.disable_adapters
                or layer.merged
            ):
                continue
            base_norm = None
            for adapter in layer.active_adapters:
                if adapter not in layer.lora_A:
                    continue
                if base_norm is None:
                    base_norm = _norm(layer.get_base_layer().weight)
                key = f"lora/{name or '<root>'}/{adapter}"
                metrics[f"{key}/base_norm"] = base_norm
                metrics[f"{key}/delta_norm"] = _delta_norm(layer, adapter)

    @torch.no_grad()
    def snapshot(self) -> dict[str, torch.Tensor]:
        metrics = {
            f"param/{name}/norm": _norm(parameter)
            for name, parameter in self._trainable()
        }
        self._add_lora_norms(metrics)
        return metrics

    @torch.no_grad()
    def before_update(self) -> None:
        """Sample after backward and before clipping. Missing gradients stay absent."""
        if self._pending is not None:
            raise RuntimeError("The previous sampled update is still pending")
        self._pending = {
            name: _Sample(
                parameter,
                parameter.clone(),
                _norm(parameter.grad) if parameter.grad is not None else None,
            )
            for name, parameter in self._trainable()
        }

    @torch.no_grad()
    def after_update(self) -> dict[str, torch.Tensor]:
        """Consume one sample after the optimizer step and measure the actual update."""
        samples, self._pending = self._pending, None
        if samples is None:
            raise RuntimeError("Call before_update() before after_update()")

        metrics = {}
        for name, sample in samples.items():
            key = f"param/{name}"
            metrics[f"{key}/before_norm"] = _norm(sample.before)
            if sample.grad_norm is not None:
                metrics[f"{key}/grad_norm"] = sample.grad_norm
            metrics[f"{key}/after_norm"] = _norm(sample.parameter)
            metrics[f"{key}/update_norm"] = _norm(sample.before.sub_(sample.parameter))
        self._add_lora_norms(metrics)
        return metrics
