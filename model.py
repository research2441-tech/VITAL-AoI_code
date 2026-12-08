"""On-device deterioration forecaster: a small causal temporal convolutional network (TCN) and its int8 emulation.

Input at minute t (16 channels, computed on the wearable from its own carried-forward readings):
  5 standardised vitals (0 when unavailable), 5 availability flags, 5 NEWS2 component scores / 3,
  aggregate of the five components / 15.
Target: the urgent NEWS2 state (aggregate >= 5 or a single component of 3) is reached within the next H minutes,
defined only for minutes that are not already urgent.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MU = np.array([18.0, 96.0, 120.0, 85.0, 37.0], np.float32)
SD = np.array([6.0, 3.0, 25.0, 20.0, 0.8], np.float32)
DIL = (1, 2, 4, 8, 16)
CH = 16
HORIZON = 30


def features(stay):
    ff = stay['ff']
    av = (~np.isnan(ff)).astype(np.float32)
    z = np.where(av > 0, (np.nan_to_num(ff) - MU) / SD, 0.0).astype(np.float32)
    z = np.clip(z, -5, 5)
    sc = stay['score'].astype(np.float32)
    return np.concatenate([z, av, sc / 3.0, sc.sum(1, keepdims=True) / 15.0], 1).astype(np.float32)


def targets(stay, horizon=HORIZON):
    u = stay['urgent'].astype(np.int32)
    T = len(u)
    c = np.concatenate([[0], np.cumsum(u)])
    idx = np.arange(T)
    fut = c[np.minimum(idx + 1 + horizon, T)] - c[idx + 1]
    y = (fut > 0).astype(np.float32)
    mask = (u == 0).astype(np.float32)
    return y, mask


class TCN(nn.Module):
    def __init__(self, cin=16, ch=CH, dil=DIL):
        super().__init__()
        self.inp = nn.Conv1d(cin, ch, 1)
        self.convs = nn.ModuleList([nn.Conv1d(ch, ch, 3, dilation=d) for d in dil])
        self.head = nn.Conv1d(ch, 1, 1)
        self.dil = dil

    def forward(self, x, fq=None):
        """x: (B, C, T). fq: optional dict of activation scales for int8 fake quantisation."""
        q = (lambda v, k: v) if fq is None else (lambda v, k: fake_quant(v, fq[k]))
        h = F.relu(self.inp(q(x, 'in')))
        for i, (conv, d) in enumerate(zip(self.convs, self.dil)):
            hp = F.pad(q(h, 'h%d' % i), (2 * d, 0))
            h = h + F.relu(conv(hp))
        return self.head(q(h, 'out')).squeeze(1)


def prior_correct(p, prev):
    """Undo the class re-weighting of the training loss: maps a probability learned with positive weight
    rho = (1 - prev) / prev back to the training prevalence (standard prior-shift correction)."""
    rho = (1.0 - prev) / prev
    p = np.asarray(p, float)
    return p / (p + rho * (1.0 - p))


def fake_quant(v, scale):
    return torch.clamp(torch.round(v / scale), -128, 127) * scale


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def streaming_macs(m):
    """Multiply-accumulates for one new minute when past activations are cached (causal streaming)."""
    cin = m.inp.in_channels
    return cin * CH + len(m.convs) * CH * CH * 3 + CH


def quantise_weights(m):
    """Per-output-channel symmetric int8 weights, int32 biases; returns a dequantised copy and the byte size."""
    import copy
    mq = copy.deepcopy(m)
    nbytes = 0
    with torch.no_grad():
        for mod in mq.modules():
            if isinstance(mod, nn.Conv1d):
                w = mod.weight
                s = w.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-8) / 127.0
                mod.weight.copy_(torch.clamp(torch.round(w / s), -127, 127) * s)
                nbytes += w.numel() + 4 * mod.bias.numel() + 4 * s.numel()
    return mq, nbytes


def calibrate(m, xs):
    """Per-tensor activation scales (99.99th percentile of |activation|) from calibration windows."""
    acts = {}
    hooks = {}

    def rec(k, v):
        acts.setdefault(k, []).append(v.detach().abs().flatten())

    with torch.no_grad():
        for x in xs:
            rec('in', x)
            h = F.relu(m.inp(x))
            for i, (conv, d) in enumerate(zip(m.convs, m.dil)):
                rec('h%d' % i, h)
                h = h + F.relu(conv(F.pad(h, (2 * d, 0))))
            rec('out', h)
    for k, v in acts.items():
        v = torch.cat(v)
        hooks[k] = float(torch.quantile(v[:2_000_000], 0.9999)) / 127.0 + 1e-8
    return hooks


def predict(m, stays, fq=None, device='cpu'):
    out = []
    m.eval()
    with torch.no_grad():
        for s in stays:
            x = torch.from_numpy(features(s).T[None]).to(device)
            out.append(torch.sigmoid(m(x, fq)).cpu().numpy()[0])
    return out
