"""Reusable CUDA Graph trainer and memory accounting for conservative force potentials."""

from __future__ import annotations

import gc
from typing import Callable

import torch
import torch.nn as nn


class CUDAGraphForceTrainer:
    """Static-shape CUDA Graph trainer for conservative force potentials (create_graph=True).

    Handles:
      - Automatic graph capture & recapture when ``(device, dtype, R.shape)`` changes.
      - Persistent non-default capture stream shared across warmup, capture, recapture,
        and eager partial-batch fallback so PyTorch's ``AccumulateGrad`` stays stream-consistent.
      - Exact final partial batches via eager fallback (zero dropped samples, zero padding bias).
      - Exact checkpoint/restart via ``state_dict()`` / ``load_state_dict()`` on model+optimizer.
      - Graceful CPU fallback (runs identical eager ``backward_step``).

    Execution constraint:
      - Always invoke ``optimizer.zero_grad(set_to_none=False)`` after graph capture so the
        ``.grad`` buffer addresses baked into captured CUDA Graph replay kernels stay valid.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        force_weight: float = 10.0,
        grad_clip: float = 10.0,
        use_cuda_graph: bool = True,
        warmup_iters: int = 3,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.force_weight = float(force_weight)
        self.grad_clip = float(grad_clip)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.warmup_iters = int(warmup_iters)

        self._sig: tuple | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._stream: torch.cuda.Stream | None = None
        self._s_R: torch.Tensor | None = None
        self._s_Et: torch.Tensor | None = None
        self._s_Ft: torch.Tensor | None = None
        self._s_loss: torch.Tensor | None = None
        self._primary_bs: int | None = None
        self.n_captures: int = 0
        self.n_replays: int = 0
        self.n_eager_steps: int = 0

    def _get_capture_stream(self, device: torch.device) -> torch.cuda.Stream:
        """Return a persistent non-default stream so AccumulateGrad stays stream-consistent.

        Warmup, capture, recapture, and eager partial-batch fallback must all execute
        ``backward()`` on the same stream; otherwise PyTorch caches ``AccumulateGrad``
        on one stream and emits a cross-stream mismatch warning on subsequent steps.
        """
        if self._stream is None or self._stream.device != device:
            self._stream = torch.cuda.Stream(device=device)
        return self._stream

    def reset_graph(self) -> None:
        self._graph = None
        self._sig = None
        self._s_R = None
        self._s_Et = None
        self._s_Ft = None
        self._s_loss = None
        self.n_captures = 0

    def _backward_step(self, R: torch.Tensor, Et: torch.Tensor, Ft: torch.Tensor) -> torch.Tensor:
        self.optimizer.zero_grad(set_to_none=False)
        Rr = R.detach().requires_grad_(True)
        E = self.model.energy(Rr)
        g = torch.autograd.grad(
            E.sum(), Rr, create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        F = torch.zeros_like(Rr) if g is None else -g
        loss = (E - Et).pow(2).mean() + self.force_weight * (F - Ft).pow(2).mean()
        loss.backward()
        return loss

    def _capture(self, R: torch.Tensor, Et: torch.Tensor, Ft: torch.Tensor) -> None:
        assert R.device.type == "cuda"
        self._s_R = R.detach().clone()
        self._s_Et = Et.detach().clone()
        self._s_Ft = Ft.detach().clone()
        stream = self._get_capture_stream(R.device)
        cur = torch.cuda.current_stream(R.device)
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            for _ in range(self.warmup_iters):
                self._backward_step(self._s_R, self._s_Et, self._s_Ft)
        cur.wait_stream(stream)
        torch.cuda.synchronize(R.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._s_loss = self._backward_step(self._s_R, self._s_Et, self._s_Ft)
        cur.wait_stream(stream)
        torch.cuda.synchronize(R.device)
        self._graph = graph
        self._sig = (R.device, R.dtype, tuple(R.shape))
        self.n_captures += 1

    def step(
        self,
        R: torch.Tensor,
        Et: torch.Tensor,
        Ft: torch.Tensor,
        *,
        is_partial: bool = False,
    ) -> tuple[float, float]:
        """Run one forward + force-grad + backward + clip + optimizer step.

        If ``is_partial=True`` and a graph is already captured for the primary batch size,
        falls back to eager on the same persistent capture stream (zero dropped samples,
        zero padding bias, and zero AccumulateGrad stream mismatch).
        Returns ``(loss_value, pre_clip_grad_norm)``.
        """
        can_cg = self.use_cuda_graph and R.device.type == "cuda" and not is_partial
        if can_cg:
            sig = (R.device, R.dtype, tuple(R.shape))
            if self._graph is None or self._sig != sig:
                self._capture(R, Et, Ft)
                self._primary_bs = R.shape[0]
            assert self._s_R is not None and self._s_Et is not None and self._s_Ft is not None
            assert self._graph is not None and self._s_loss is not None
            self._s_R.copy_(R)
            self._s_Et.copy_(Et)
            self._s_Ft.copy_(Ft)
            self._graph.replay()
            loss_val = float(self._s_loss.detach().item())
            self.n_replays += 1
        elif self.use_cuda_graph and R.device.type == "cuda":
            stream = self._get_capture_stream(R.device)
            cur = torch.cuda.current_stream(R.device)
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                loss = self._backward_step(R, Et, Ft)
                loss_val = float(loss.detach().item())
            cur.wait_stream(stream)
            self.n_eager_steps += 1
        else:
            loss = self._backward_step(R, Et, Ft)
            loss_val = float(loss.detach().item())
            self.n_eager_steps += 1

        gn = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item())
        self.optimizer.step()
        return loss_val, gn


def measure_single_step_memory(
    step_fn: Callable[[nn.Module], torch.Tensor],
    ctor: Callable[[], nn.Module],
    device: torch.device,
) -> tuple[float, float]:
    """Measure strictly separated ``(single_step_saved_mb, single_step_alloc_mb)``.

    ``single_step_saved_mb`` counts unique storages captured by autograd's
    ``saved_tensors_hooks`` during the forward/derivative pass (excludes CUDA caching
    allocator and CUDA Graph pool). ``single_step_alloc_mb`` records peak
    ``torch.cuda.max_memory_allocated()`` across forward + backward (excludes graph pool
    and Adam moments). Returns ``0.0`` for ``alloc_mb`` on CPU.
    """
    saved_bytes = 0
    seen: set[int] = set()

    def _pack(t: torch.Tensor) -> torch.Tensor:
        nonlocal saved_bytes
        key = t.untyped_storage().data_ptr()
        if key not in seen:
            seen.add(key)
            saved_bytes += t.untyped_storage().nbytes()
        return t

    def _unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = ctor().to(device)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        loss = step_fn(model)
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        alloc_mb = torch.cuda.max_memory_allocated(device) / 1e6
    else:
        alloc_mb = 0.0
    saved_mb = saved_bytes / 1e6
    del model, loss
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return saved_mb, alloc_mb
