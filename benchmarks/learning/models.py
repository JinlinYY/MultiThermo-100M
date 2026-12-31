"""Permutation-equivariant prediction, no molecule IDs as features."""

import torch
from torch import nn

from benchmarks.common import CONFIG


def hidden(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())


class Interaction(nn.Module):
    """One directed, fully connected residual update. Nodes have no self-loops."""

    def __init__(self, width):
        super().__init__()
        self.message = hidden(2 * width + 3, width)
        self.update = hidden(2 * width, width)

    def forward(self, h, x, t):
        n = h.shape[1]
        receiver = h.unsqueeze(2).expand(-1, -1, n - 1, -1)
        sender = h[:, self.neighbors]
        xi = x.unsqueeze(2).expand(-1, -1, n - 1, -1)
        xj = x[:, self.neighbors]
        temp = t.unsqueeze(2).expand_as(xi)
        messages = self.message(torch.cat([receiver, sender, xi, xj, temp], -1))
        return h + self.update(torch.cat([h, (xj * messages).sum(2)], -1))

    def set_order(self, n, device):
        self.neighbors = torch.tensor(
            [[j for j in range(n) if j != i] for i in range(n)], device=device
        )


class MixtureNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        width = CONFIG["width"]
        assert kind in ("sets", "graph")
        self.encoder = hidden(14, width)
        self.layers = nn.ModuleList(
            [Interaction(width) for _ in range(2 if kind == "graph" else 0)]
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width + 2, width),
            nn.SiLU(),
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def set_order(self, n):
        for layer in self.layers:
            layer.set_order(n, next(self.parameters()).device)

    def forward(self, d, x, temp):
        x = x.unsqueeze(-1)
        t = temp[:, None, None].expand_as(x)
        h = self.encoder(torch.cat([d, x, t], -1))
        for layer in self.layers:
            h = layer(h, x, t)
        z = (x * h).sum(1, keepdim=True).expand_as(h)
        return self.head(torch.cat([h, z, x, t], -1)).squeeze(-1)


def check_networks():
    torch.manual_seed(17)
    for kind in ("sets", "graph"):
        net = MixtureNet(kind)
        for n in (2, 3, 4):
            net.set_order(n)
            d = torch.randn(8, n, 12)
            x = torch.rand(8, n)
            x /= x.sum(1, keepdim=True)
            t = torch.rand(8)
            perm = torch.randperm(n)
            y = net(d, x, t)
            yp = net(d[:, perm], x[:, perm], t)
            torch.testing.assert_close(y[:, perm], yp, atol=1e-5, rtol=0)
            torch.testing.assert_close((y * x).sum(1), (yp * x[:, perm]).sum(1), atol=1e-5, rtol=0)
            if n < 4:
                net.set_order(4)
                padded = net(
                    torch.nn.functional.pad(d, (0, 0, 0, 4 - n)),
                    torch.nn.functional.pad(x, (0, 4 - n)),
                    t,
                )
                torch.testing.assert_close(y, padded[:, :n], atol=1e-5, rtol=0)
