import math

import torch
from torch import nn

LOG_2PI = math.log(2 * math.pi)


def normal_log_prob(z):
    return -0.5 * (z ** 2).sum(-1) - LOG_2PI


class RealNVP(nn.Module):
    def __init__(self, cond, hidden=128, layers=8):
        super().__init__()
        self.base = nn.Linear(cond, 4)
        self.couplings = nn.ModuleList(nn.Sequential(nn.Linear(1 + cond, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                                     nn.Linear(hidden, 2)) for _ in range(layers))
        for c in self.couplings:
            nn.init.zeros_(c[-1].weight)
            nn.init.zeros_(c[-1].bias)

    def to_base(self, y, h):
        mu, log_scale = self.base(h).split(2, -1)
        log_scale = log_scale.clamp(-6, 3)
        z = (y - mu) * torch.exp(-log_scale)
        logdet = -log_scale.sum(-1)
        for k, net in enumerate(self.couplings):
            a, b = (0, 1) if k % 2 == 0 else (1, 0)
            s, t = net(torch.cat([z[:, a:a + 1], h], -1)).unbind(-1)
            s = 3 * torch.tanh(s / 3)
            zb = z[:, b] * torch.exp(s) + t
            z = torch.stack([z[:, 0], zb] if b == 1 else [zb, z[:, 1]], -1)
            logdet = logdet + s
        return z, logdet

    def log_prob(self, y, h):
        z, logdet = self.to_base(y, h)
        return normal_log_prob(z) + logdet

    def loss(self, y, h):
        return -self.log_prob(y, h).mean()

    def sample(self, h, n):
        h = h.repeat_interleave(n, 0)
        z = torch.randn(len(h), 2, device=h.device)
        logp = normal_log_prob(z)
        for k in reversed(range(len(self.couplings))):
            a, b = (0, 1) if k % 2 == 0 else (1, 0)
            s, t = self.couplings[k](torch.cat([z[:, a:a + 1], h], -1)).unbind(-1)
            s = 3 * torch.tanh(s / 3)
            zb = (z[:, b] - t) * torch.exp(-s)
            z = torch.stack([z[:, 0], zb] if b == 1 else [zb, z[:, 1]], -1)
            logp = logp + s
        mu, log_scale = self.base(h).split(2, -1)
        log_scale = log_scale.clamp(-6, 3)
        y = z * torch.exp(log_scale) + mu
        logp = logp - log_scale.sum(-1)
        return y.view(-1, n, 2), logp.view(-1, n)


class ODEFlow(nn.Module):
    def __init__(self, cond, hidden=128, matching=False, train_steps=8, eval_steps=16):
        super().__init__()
        self.matching, self.train_steps, self.eval_steps = matching, train_steps, eval_steps
        self.net = nn.Sequential(nn.Linear(2 + 3 + cond, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def field(self, x, tau, h):
        tau = tau.expand(len(x), 1)
        return self.net(torch.cat([x, tau, torch.sin(math.pi * tau), torch.cos(math.pi * tau), h], -1))

    def field_div(self, x, tau, h, create_graph):
        with torch.enable_grad():
            x = x if x.requires_grad else x.detach().requires_grad_(True)
            v = self.field(x, tau, h)
            div = sum(torch.autograd.grad(v[:, i].sum(), x, create_graph=create_graph, retain_graph=True)[0][:, i] for i in range(2))
        return v, div

    def integrate(self, x, h, t0, t1, steps, with_div, create_graph=False):
        dt = (t1 - t0) / steps
        acc = torch.zeros(len(x), device=x.device)
        for i in range(steps):
            t = torch.full((1, 1), t0 + i * dt, device=x.device)
            if not with_div:
                k1 = self.field(x, t, h)
                k2 = self.field(x + dt / 2 * k1, t + dt / 2, h)
                k3 = self.field(x + dt / 2 * k2, t + dt / 2, h)
                k4 = self.field(x + dt * k3, t + dt, h)
                x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                continue
            k1, d1 = self.field_div(x, t, h, create_graph)
            k2, d2 = self.field_div(x + dt / 2 * k1, t + dt / 2, h, create_graph)
            k3, d3 = self.field_div(x + dt / 2 * k2, t + dt / 2, h, create_graph)
            k4, d4 = self.field_div(x + dt * k3, t + dt, h, create_graph)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            acc = acc + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
            if not create_graph:
                x, acc = x.detach(), acc.detach()
        return x, acc

    def log_prob(self, y, h, create_graph=False):
        steps = self.train_steps if create_graph else self.eval_steps
        z, acc = self.integrate(y, h, 1.0, 0.0, steps, True, create_graph)
        return normal_log_prob(z) + acc

    def loss(self, y, h):
        if not self.matching:
            return -self.log_prob(y, h, create_graph=True).mean()
        z = torch.randn_like(y)
        tau = torch.rand(len(y), 1, device=y.device)
        v = self.net(torch.cat([(1 - tau) * z + tau * y, tau, torch.sin(math.pi * tau), torch.cos(math.pi * tau), h], -1))
        return ((v - (y - z)) ** 2).sum(-1).mean()

    def sample(self, h, n):
        h = h.repeat_interleave(n, 0)
        z = torch.randn(len(h), 2, device=h.device)
        y, acc = self.integrate(z, h, 0.0, 1.0, self.eval_steps, True)
        return y.view(-1, n, 2), (normal_log_prob(z) - acc).view(-1, n)


def make_flow(kind, cond):
    if kind == "realnvp":
        return RealNVP(cond)
    if kind in ("cnf", "fm"):
        return ODEFlow(cond, matching=kind == "fm")
    raise ValueError(kind)