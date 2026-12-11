"""Conditional histogram Flow Matching and exact-divergence density evaluation.

The ODE runs from observed data (t=0) to a standard Gaussian (t=1).
Its time is an interpolation coordinate, not lumisection time. Unlike an AE,
the training target is a velocity and the anomaly statistic uses density.
"""

import math
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from src.config import FLOW_MATCHING


NAME = FLOW_MATCHING
SETTINGS = dict(hidden=(256, 256), epochs=200, lr=.001, weight_decay=1e-5,
                patience=15, batch_size=512, likelihood_steps=32,
                likelihood_method='midpoint', likelihood_batch_size=256)


class VelocityField(nn.Module):
    """A joint vector field with two SiLU layers and fixed time features."""

    def __init__(self, dimensions, context_dim, hidden=(256, 256)):
        super().__init__()
        self.dimensions, self.context_dim = int(dimensions), int(context_dim)
        if (self.dimensions < 1 or self.context_dim < 0 or len(hidden) != 2
                or any(int(width) != width or width < 1 for width in hidden)):
            raise ValueError('Expected positive dimensions and two hidden widths')
        self.register_buffer('time_frequencies', math.pi*2.**torch.arange(4))
        self.input = nn.Linear(self.dimensions+self.context_dim+9, int(hidden[0]))
        self.hidden = nn.Linear(int(hidden[0]), int(hidden[1]))
        self.output = nn.Linear(int(hidden[1]), self.dimensions)
        # Begin at the identity flow. The preceding layers learn once the final
        # layer acquires nonzero weights; this avoids a large random initial ODE.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _activations(self, values, time, context):
        if (values.ndim != 2 or values.shape[1] != self.dimensions
                or context.shape != (len(values), self.context_dim)):
            raise ValueError('Expected aligned histogram vectors and context')
        time = torch.as_tensor(time, dtype=values.dtype, device=values.device)
        if time.ndim == 0:
            time = time.expand(len(values), 1)
        elif time.shape == (len(values),):
            time = time[:, None]
        if time.shape != (len(values), 1):
            raise ValueError('Expected one interpolation time per observation')
        phase = time*self.time_frequencies
        inputs = torch.cat((values, context, time, phase.sin(), phase.cos()), dim=1)
        first = self.input(inputs)
        second = self.hidden(F.silu(first))
        return first, second

    def forward(self, values, time, context):
        _, second = self._activations(values, time, context)
        return self.output(F.silu(second))

    def divergence_kernel(self):
        """Freeze the weight-only part of the exact Jacobian trace for an ODE."""
        first = self.input.weight[:, :self.dimensions]
        return self.hidden.weight*(first@self.output.weight).T

    def velocity_and_divergence(self, values, time, context, kernel=None):
        """Compute trace(df/dx), holding time and context fixed.

        For f=W3 SiLU(W2 SiLU(W1 x)), cyclic invariance of the trace gives
        div(f)=sum_j d2_j sum_i d1_i W2_ji (W1x W3)_ij. Thus no full D-by-D
        Jacobian, stochastic trace estimate or backward pass is needed.
        """
        first, second = self._activations(values, time, context)
        sigmoid_first, sigmoid_second = first.sigmoid(), second.sigmoid()
        derivative_first = sigmoid_first*(1+first*(1-sigmoid_first))
        derivative_second = sigmoid_second*(1+second*(1-sigmoid_second))
        kernel = self.divergence_kernel() if kernel is None else kernel
        divergence = ((derivative_first@kernel.T)*derivative_second).sum(dim=1)
        return self.output(F.silu(second)), divergence


def build_model(dimensions, context_dim, settings=None):
    settings = SETTINGS if settings is None else settings
    return VelocityField(dimensions, context_dim, tuple(settings['hidden']))


def flow_matching_loss(model, values, context, *, generator=None):
    """Regress epsilon-x along x_t=(1-t)x+t epsilon, with epsilon~N(0,I)."""
    if not len(values):
        raise ValueError('Flow Matching needs a nonempty training batch')
    time = torch.rand((len(values), 1), device=values.device, dtype=values.dtype,
                      generator=generator)
    noise = torch.randn(values.shape, device=values.device, dtype=values.dtype,
                        generator=generator)
    mixed = (1-time)*values+time*noise
    return F.mse_loss(model(mixed, time, context), noise-values)


def negative_log_likelihood(model, values, context, *, steps=32, method='midpoint',
                            batch_size=256, return_diagnostics=False):
    """Integrate data to Gaussian and return transformed-space NLL per row.

    log p(x)=log N(x_1;0,I)+integral_0^1 div(f(x_t,t)) dt. This function does
    not add the input transformation's Jacobian; the caller must retain that
    distinction when reporting density. NLL is a real value, not a probability,
    and need not be positive. Exact trace removes Hutchinson sampling noise.
    """
    if (isinstance(steps, bool) or int(steps) != steps or steps < 1
            or isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1
            or method not in ('midpoint', 'rk4')):
        raise ValueError('Expected positive integer steps/batch size and midpoint or rk4')
    values, context = torch.as_tensor(values), torch.as_tensor(context)
    if values.ndim != 2 or context.ndim != 2 or len(values) != len(context) or not len(values):
        raise ValueError('Expected aligned nonempty histogram and context matrices')
    parameter = next(model.parameters(), values)
    device, dtype = parameter.device, parameter.dtype
    result = np.empty(len(values), dtype=np.float64)
    base_nll, log_jacobian = np.empty_like(result), np.empty_like(result)
    started, was_training = perf_counter(), model.training
    model.eval()
    try:
        with torch.no_grad():
            kernel = model.divergence_kernel()
            dt = 1./int(steps)
            for first in range(0, len(values), int(batch_size)):
                last = min(first+int(batch_size), len(values))
                state = values[first:last].to(device=device, dtype=dtype)
                condition = context[first:last].to(device=device, dtype=dtype)
                if not torch.isfinite(state).all() or not torch.isfinite(condition).all():
                    raise ValueError('Histogram inputs and context must be finite')
                correction = torch.zeros(len(state), dtype=dtype, device=device)
                for step in range(int(steps)):
                    time = step*dt
                    first_velocity, first_trace = model.velocity_and_divergence(
                        state, time, condition, kernel)
                    middle_velocity, middle_trace = model.velocity_and_divergence(
                        state+.5*dt*first_velocity, time+.5*dt, condition, kernel)
                    if method == 'midpoint':
                        state = state+dt*middle_velocity
                        correction = correction+dt*middle_trace
                    else:
                        third_velocity, third_trace = model.velocity_and_divergence(
                            state+.5*dt*middle_velocity, time+.5*dt, condition, kernel)
                        last_velocity, last_trace = model.velocity_and_divergence(
                            state+dt*third_velocity, time+dt, condition, kernel)
                        state = state+(dt/6)*(first_velocity+2*middle_velocity+2*third_velocity+last_velocity)
                        correction = correction+(dt/6)*(first_trace+2*middle_trace+2*third_trace+last_trace)
                gaussian = .5*(state.square()+math.log(2*math.pi)).sum(dim=1)
                nll = gaussian-correction
                if not torch.isfinite(nll).all():
                    raise FloatingPointError(f'Nonfinite ODE likelihood at rows {first}:{last}')
                result[first:last] = nll.cpu().numpy()
                base_nll[first:last] = gaussian.cpu().numpy()
                log_jacobian[first:last] = correction.cpu().numpy()
    finally:
        model.train(was_training)
    if return_diagnostics:
        return result, dict(method=method, steps=int(steps), divergence='exact',
                            observations=len(values), seconds=perf_counter()-started,
                            base_nll=base_nll, log_jacobian=log_jacobian)
    return result
