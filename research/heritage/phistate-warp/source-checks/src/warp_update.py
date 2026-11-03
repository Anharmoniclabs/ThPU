"""Per-update autograd reuse for PhiState's exact existing spectral operators.

For u[t] and h[t]=Re(c a**t), GoldenState.forward evaluates linear convolution.
For all sequence lengths sharing one FFT length, use the longest kernel in that
group. Longer causal taps cannot affect earlier outputs; L >= T_max + T_i - 1.
The gain matrix and spectrum depend on weights, not examples. Hold weights fixed
during gradient accumulation. Each temporary leaf accumulates d(loss)/d(operator)
across microbatches. One final VJP transfers these gradients to the real weights.
"""
import contextlib
import time
import types
from collections import defaultdict

import torch
import torch.nn.functional as F


def fft_length(t):
    return 1 << (2*t-1).bit_length()


def spectrum(memory, t):
    poles, readout = memory.parameters_for_kernel()
    powers = torch.arange(t, device=poles.device, dtype=poles.real.dtype)[:, None]
    kernel = ((poles[None, :] ** powers) * readout[None, :]).real
    return torch.fft.rfft(kernel.T, n=fft_length(t), dim=-1)


def gain_matrix(mixer):
    gain = 1.0 + 0.5 * torch.tanh(mixer.gain_raw)
    return ((mixer.basis.conj() * gain.unsqueeze(0)) @ mixer.basis.T).real


class PreparedUpdate:
    def __init__(self, model, lengths):
        self.model = model
        self.lengths = {}
        for length in lengths:
            key = fft_length(length)
            self.lengths[key] = max(length, self.lengths.get(key, 0))
        self.restore = []
        self.outputs, self.leaves = [], []
        self.finished = False

    def leaf(self, tensor):
        proxy = tensor.detach().requires_grad_(True)
        self.outputs.append(tensor)
        self.leaves.append(proxy)
        return proxy

    def replace(self, module, fn):
        # Preserve inherited methods and restore even if an update raises.
        self.restore.append((module, module.__dict__.get("forward")))
        module.forward = types.MethodType(fn, module)

    def install(self):
        for b in self.model.blocks:
            if b.memory is None or b.mixer is None:
                raise ValueError("This WARP backend requires PhiState spectral memory and mixer.")
            table = {key: self.leaf(spectrum(b.memory, n)) for key, n in self.lengths.items()}
            def memory_forward(layer, x, table=table):
                t = x.shape[1]
                length = fft_length(t)
                u = layer._input(x)
                f = torch.fft.rfft(u.transpose(1, 2), n=length, dim=-1)
                y = torch.fft.irfft(f * table[length].unsqueeze(0), n=length, dim=-1)
                return layer.output_proj(y[:, :, :t].transpose(1, 2))
            self.replace(b.memory, memory_forward)
            matrix = self.leaf(gain_matrix(b.mixer))
            def mixer_forward(layer, x, matrix=matrix):
                return (x.reshape(*x.shape[:-1], -1, layer.group) @ matrix).reshape_as(x)
            self.replace(b.mixer, mixer_forward)

    def finish(self):
        if self.finished:
            raise RuntimeError("Prepared spectra already backpropagated")
        if any(proxy.grad is None for proxy in self.leaves):
            raise RuntimeError("A planned kernel was unused; refusing the optimizer step")
        torch.autograd.backward(self.outputs, [p.grad for p in self.leaves])
        self.finished = True

    def close(self):
        for obj, old in reversed(self.restore):
            if old is None:
                del obj.forward
            else:
                obj.forward = old
        self.restore.clear()
        self.outputs.clear()
        self.leaves.clear()


@contextlib.contextmanager
def spectral_update(model, lengths):
    plan = PreparedUpdate(model, lengths)
    try:
        plan.install()
        yield plan
    finally:
        plan.close()


def tensor_penalty(model):
    # Identical objective to PhiStateMoELM.router_penalty(), without materializing
    # .item()/.tolist() diagnostics on every microbatch in either benchmark arm.
    aux = torch.stack([b.ff.last_aux for b in model.blocks]).mean()
    z = torch.stack([b.ff.last_z for b in model.blocks]).mean()
    return model.cfg.router_aux_weight * aux + model.cfg.router_z_weight * z


def update(model, optimizer, batches, backend, probe=False, clip=1.0):
    optimizer.zero_grad(set_to_none=True)
    model.train()
    losses, sample_logits = [], []
    context = (spectral_update(model, [x.shape[1] for x, _ in batches])
               if backend == "warp" else contextlib.nullcontext(None))
    with context as plan:
        for x, y in batches:
            logits = model(x)
            # Per-example normalized NLL. A long Python answer does not get
            # extra weight simply because it contains more tokens.
            nll = F.cross_entropy(logits.flatten(0,1), y.flatten(),
                                  ignore_index=-100, reduction="mean")
            loss = nll + tensor_penalty(model)
            (loss / len(batches)).backward()
            losses.append(loss.detach())
            if probe:
                sample_logits.append(logits.detach().cpu().clone())
        if plan is not None:
            plan.finish()
    value = torch.stack(losses).mean()
    if not bool(torch.isfinite(value)):
        raise FloatingPointError("Nonfinite objective; no optimizer step applied")
    gradients = ({n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()
                  if p.grad is not None} if probe else None)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return float(value.detach()), sample_logits, gradients
