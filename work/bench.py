import time
import torch
import torch.nn as nn

torch.manual_seed(0)


def bench(name, model, x, y, steps=12):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.L1Loss()
    # warmup
    for _ in range(2):
        opt.zero_grad()
        out = model(x)
        l = lossf(out, y)
        l.backward()
        opt.step()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        out = model(x)
        l = lossf(out, y)
        l.backward()
        opt.step()
    dt = (time.perf_counter() - t0) / steps
    px = x.shape[0] * x.shape[-1] * x.shape[-2]
    print(f"{name:34s} {dt*1e3:7.1f} ms/step  {px/dt/1e3:8.1f} kpx/s")


class MLP672(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(672, 192), nn.LeakyReLU(0.1),
            nn.Linear(192, 128), nn.LeakyReLU(0.1),
            nn.Linear(128, 64), nn.LeakyReLU(0.1),
            nn.Linear(64, 16), nn.LeakyReLU(0.1),
            nn.Linear(16, 3), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def conv_net(c0, c1, c2, c3):
    return nn.Sequential(
        nn.Conv2d(3, c0, 3, padding=1), nn.BatchNorm2d(c0), nn.ReLU(),
        nn.Conv2d(c0, c0, 3, padding=1), nn.BatchNorm2d(c0), nn.ReLU(),
        nn.Conv2d(c0, c1, 3, stride=2, padding=1), nn.BatchNorm2d(c1), nn.ReLU(),
        nn.Conv2d(c1, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(),
        nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.BatchNorm2d(c2), nn.ReLU(),
        nn.Conv2d(c2, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(),
        nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.BatchNorm2d(c3), nn.ReLU(),
        nn.Upsample(scale_factor=8, mode="nearest"),
        nn.Conv2d(c3, 3, 1),
    )


if __name__ == "__main__":
    for bs in (1024, 4096):
        x = torch.randn(bs, 672)
        m = MLP672()
        print("MLP params", sum(p.numel() for p in m.parameters()))
        bench(f"MLP672 bs={bs}", m, x, torch.rand(bs, 3))

    for size, bs in ((64, 8), (128, 4), (96, 4)):
        x = torch.randn(bs, 3, size, size)
        y = torch.rand(bs, 3, size, size)
        for cfgs in [(16, 24, 32, 48), (24, 32, 48, 64), (32, 48, 64, 96)]:
            m = conv_net(*cfgs)
            n = sum(p.numel() for p in m.parameters())
            bench(f"conv{cfgs} {size}x{size} bs={bs} p={n}", m, x, y)
