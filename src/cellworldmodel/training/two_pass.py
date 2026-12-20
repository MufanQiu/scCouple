"""Opt-in memory option of the training update (default off): a function-preserving two-pass backward.

The stochastic-landscape residual folds the K noise samples into the feature batch and keeps the second-order graph
of -grad_z U, so an update with the composition term (direct, first and composed clouds on top of the main batch)
can exceed the GPU memory at large batches (for example 512 sources x K = 8).  ``TwoPassModel`` wraps the model for
one update:

* pass 1: every model call of the update (the forward samples and the potentials; the representative mean is passed
  through unchanged) is evaluated in row chunks without keeping the parameter graph, and the loss code receives leaf
  tensors; ``loss.backward()`` then leaves on each leaf the gradient of the full-batch loss with respect to that
  output (and gives the loss balancer its own gradients);
* pass 2 (``backward()``): each recorded call is recomputed per chunk of rows with the full graph, the same inputs and
  the same noise, and the cached output gradients are backpropagated; parameter gradients accumulate across chunks.
  Calls are processed in reverse order, and a call whose input carries a graph (the composition continuation reads
  the first-hop output; the downhill term reads the representative mean, whose time gate is a parameter) sends its
  input gradient back through that graph, so an earlier call has its complete output gradient before it is
  recomputed.

This equals one-pass backpropagation (up to float rounding of the chunked kernels) when every output row depends only
on its own input row, time and noise -- true of the Waddington-DiT and DriftDiT residuals, whose attention runs over a
cell's own tokens; there is no batch-level context (models with ``context_for`` are refused) -- and when the model
draws no random numbers in its forward (the noise is an input).  The training loop refuses the option for terms that
read the model outside these calls or need model-parameter gradients inside the loss.
"""
from __future__ import annotations

import torch


class TwoPassModel:
    """Stand-in for ``model`` inside one training update (see the module docstring); ``rows`` bounds the model rows
    (sources x samples) evaluated at once in either pass."""

    def __init__(self, model: torch.nn.Module, rows: int):
        if hasattr(model, "context_for"):
            raise ValueError("two-pass backward needs row-independent outputs; a model with context_for is refused")
        if int(rows) < 1:
            raise ValueError("two_pass_backward_rows must be a positive integer")
        self.model = model
        self.rows = int(rows)
        self.calls: list[dict] = []

    def __getattr__(self, name):
        # Attributes the update reads besides the recorded calls (``dim``, ``training``, ...) come from the model.
        return getattr(self.__dict__["model"], name)

    # ------------------------------------------------------------------ pass 1

    def __call__(self, z, delta, epsilon, action=None, preserve_source_grad=False, input_grad=False):
        if action is not None or input_grad:
            raise NotImplementedError("two-pass backward supports the action-free, input_grad=False forward")
        per = max(1, self.rows // int(epsilon.shape[1]))
        with torch.no_grad():
            parts = [self.model(z[i:i + per].detach(), delta[i:i + per], epsilon[i:i + per],
                                preserve_source_grad=preserve_source_grad)
                     for i in range(0, z.shape[0], per)]
        out = torch.cat(parts).detach().requires_grad_(True)
        self.calls.append({"kind": "forward", "z": z, "delta": delta, "epsilon": epsilon,
                           "preserve_source_grad": bool(preserve_source_grad), "per": per, "out": out})
        return out

    def compute_potential(self, z, delta, action=None, **kwargs):
        if action is not None or kwargs:
            raise NotImplementedError("two-pass backward supports the action- and context-free potential")
        with torch.no_grad():
            parts = [self.model.compute_potential(z[i:i + self.rows].detach(), delta[i:i + self.rows])
                     for i in range(0, z.shape[0], self.rows)]
        out = torch.cat(parts).detach().requires_grad_(True)
        self.calls.append({"kind": "potential", "z": z, "delta": delta, "per": self.rows, "out": out})
        return out

    def predict_mean(self, *args, **kwargs):
        # The representative mean is computed without the residual graph by design (create_graph=False, detached
        # components); only its time-gate graph remains, small, and is kept exactly as in one pass.
        return self.model.predict_mean(*args, **kwargs)

    # ------------------------------------------------------------------ pass 2

    def backward(self) -> None:
        """Recompute every recorded call per chunk with the full graph and backpropagate its cached gradient."""
        calls, self.calls = self.calls, []
        for call in reversed(calls):
            grad = call["out"].grad
            if grad is None:
                continue
            z = call["z"]
            needs_input = bool(z.requires_grad)
            input_grads = []
            for i in range(0, z.shape[0], call["per"]):
                zc = z[i:i + call["per"]].detach()
                if needs_input:
                    zc.requires_grad_(True)
                if call["kind"] == "forward":
                    out = self.model(zc, call["delta"][i:i + call["per"]], call["epsilon"][i:i + call["per"]],
                                     preserve_source_grad=call["preserve_source_grad"])
                else:
                    out = self.model.compute_potential(zc, call["delta"][i:i + call["per"]])
                torch.autograd.backward(out, grad[i:i + call["per"]])
                if needs_input:
                    input_grads.append(zc.grad if zc.grad is not None else torch.zeros_like(zc))
            if needs_input:
                torch.autograd.backward(z, torch.cat(input_grads))

    def reset(self) -> None:
        self.calls = []
