"""Lognormal (multiplicative) diffusion on MNIST: scaling the DSM weighting test.

Kernel and the R-factor reduction are in lognormal_common.py. MNIST is 81% exact
zeros, so pixels are shifted into (0, 1] before taking logs:

    x_0 = shift + (1 - shift) * pixel        (shift = 0.1)

Usage:
    python lognormal_mnist.py                 # 14x14, all four weightings, bs x lr sweep
    python lognormal_mnist.py --batch-size-grid 128 --lr-grid 2e-4   # single run
    python lognormal_mnist.py --size 28 --iters 20000

Data: expects the four raw MNIST .gz files in ./data. To download:
    for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
        wget -P data https://ossci-datasets.s3.amazonaws.com/mnist/$f-ubyte.gz
    done
"""

import argparse
import gzip
import os
from tqdm import trange

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lognormal_common import (WEIGHTS, LogNormalVESDE, ScoreModelMixin, TimeEmbed,
                              dsm_loss_literal, max_pairwise_y,
                              pc_sampler, verify_reduction)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_idx(path):
    with gzip.open(path, "rb") as f:
        b = f.read()
    ndim = b[3]
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(b[4 + 4 * ndim:], dtype=np.uint8).reshape(dims)


def load_mnist(size=14, shift=0.1):
    """Returns (train_x0, train_y, test_x0, test_y); x0 strictly positive."""
    names = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
    tr, trl, te, tel = [load_idx(os.path.join(DATA_DIR, n)) for n in names]

    def prep(a):
        x = torch.from_numpy(a.astype(np.float32) / 255.0)[:, None]
        if size != 28:
            x = F.avg_pool2d(x, 28 // size)
        return shift + (1.0 - shift) * x

    return (prep(tr), torch.from_numpy(trl.copy()).long(),
            prep(te), torch.from_numpy(tel.copy()).long())


def to_image(x, shift=0.1):
    """Invert the positivity shift for display and metrics."""
    return ((x - shift) / (1.0 - shift)).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, cin, cout, edim):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Linear(edim, cout)
        self.n1 = nn.GroupNorm(8, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = F.silu(self.n1(self.c1(x)))
        h = h + self.film(e)[:, :, None, None]
        h = F.silu(self.n2(self.c2(h)))
        return h + self.skip(x)


class UNet(nn.Module, ScoreModelMixin):
    """Predicts f. The sampler only ever needs s_y (see ScoreModelMixin)."""

    def __init__(self, sde, space="x", ch=64, edim=128, y_mean=0.0, y_std=1.0):
        super().__init__()
        self.sde, self.space = sde, space
        self.register_buffer("y_mean", torch.as_tensor(y_mean))
        self.register_buffer("y_std", torch.as_tensor(y_std))
        self.embed = TimeEmbed(edim)
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.d1 = Block(ch, ch, edim)
        self.down = nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1)
        self.mid = Block(2 * ch, 2 * ch, edim)
        self.up = nn.ConvTranspose2d(2 * ch, ch, 4, stride=2, padding=1)
        self.u1 = Block(2 * ch, ch, edim)
        self.out = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, y, t):
        e = self.embed(torch.log(self.sde.sigma(t)))
        h = self.inp((y - self.y_mean) / self.y_std)
        h1 = self.d1(h, e)
        h2 = self.mid(self.down(h1), e)
        h = self.u1(torch.cat([self.up(h2), h1], dim=1), e)
        return self.out(h)


# --------------------------------------------------------------------------- #
# Evaluation: Frechet distance in the features of a small MNIST classifier
# --------------------------------------------------------------------------- #
class Classifier(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.feat = nn.Sequential(nn.Flatten(),
                                  nn.Linear(64 * (size // 4) ** 2, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x, features=False):
        h = self.feat(self.body(x))
        return h if features else self.head(h)


def train_classifier(tr_x, tr_y, te_x, te_y, size, device, iters=3000, bs=256):
    clf = Classifier(size).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    tr_img, te_img = to_image(tr_x).to(device), to_image(te_x).to(device)
    tr_y, te_y = tr_y.to(device), te_y.to(device)
    for _ in range(iters):
        idx = torch.randint(0, len(tr_img), (bs,), device=device)
        loss = F.cross_entropy(clf(tr_img[idx]), tr_y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    clf.eval()
    with torch.no_grad():
        acc = (clf(te_img[:5000]).argmax(1) == te_y[:5000]).float().mean().item()
    return clf, acc


@torch.no_grad()
def frechet(clf, a, b, bs=500):
    def feats(x):
        return torch.cat([clf(x[i:i + bs], features=True)
                          for i in range(0, len(x), bs)]).double().cpu().numpy()

    fa, fb = feats(a), feats(b)
    mu_a, mu_b = fa.mean(0), fb.mean(0)
    ca = np.cov(fa, rowvar=False) + 1e-6 * np.eye(fa.shape[1])
    cb = np.cov(fb, rowvar=False) + 1e-6 * np.eye(fb.shape[1])
    # Tr((ca cb)^{1/2}) via symmetric eigendecomposition, no scipy needed
    ea, va = np.linalg.eigh(ca)
    ca_half = va @ np.diag(np.sqrt(np.clip(ea, 0, None))) @ va.T
    m = ca_half @ cb @ ca_half
    tr_sqrt = np.sqrt(np.clip(np.linalg.eigvalsh(m), 0, None)).sum()
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * tr_sqrt)


@torch.no_grad()
def class_entropy(clf, x, bs=500):
    """Entropy of the predicted class histogram; log(10) = 2.303 means all modes."""
    preds = torch.cat([clf(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])
    p = torch.bincount(preds, minlength=10).double()
    p = p / p.sum()
    return float(-(p[p > 0] * p[p > 0].log()).sum())


def grid(imgs, path, title, k=64):
    n = int(np.sqrt(k))
    fig, axes = plt.subplots(n, n, figsize=(n, n))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", default=WEIGHTS, choices=WEIGHTS)
    p.add_argument("--size", type=int, default=14, choices=[14, 28])
    p.add_argument("--shift", type=float, default=0.1)
    p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--batch-size-grid", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--lr-grid", type=float, nargs="+", default=[2e-3, 2e-4, 2e-5])
    p.add_argument("--sigma-min", type=float, default=0.01)
    p.add_argument("--sigma-max", type=float, default=None)
    p.add_argument("--n-samples", type=int, default=2000)
    p.add_argument("--sample-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=str, default="outputs_mnist")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    tr_x, tr_y, te_x, te_y = load_mnist(args.size, args.shift)
    y_train = torch.log(tr_x)
    sigma_max = args.sigma_max or max_pairwise_y(y_train)
    sde = LogNormalVESDE(args.sigma_min, sigma_max)
    print(f"data {tuple(tr_x.shape)}  x0 in [{tr_x.min():.3f}, {tr_x.max():.3f}]  "
          f"y0 in [{y_train.min():.2f}, {y_train.max():.2f}]", flush=True)
    print(f"sigma_max (max pairwise dist in log-space) = {sigma_max:.2f}", flush=True)
    verify_reduction(sde)

    y_train = y_train.to(device)
    y_mean, y_std = y_train.mean().item(), y_train.std().item()
    shape = tuple(tr_x.shape[1:])

    print("\ntraining evaluation classifier ...", flush=True)
    clf, acc = train_classifier(tr_x, tr_y, te_x, te_y, args.size, device)
    real = to_image(te_x[:args.n_samples], args.shift).to(device)
    real2 = to_image(tr_x[:args.n_samples], args.shift).to(device)
    fd_floor = frechet(clf, real2, real)
    print(f"  test accuracy {acc:.4f}   Frechet floor (real vs real) {fd_floor:.4f}",
          flush=True)
    grid(real, os.path.join(args.outdir, "real.png"), "real MNIST")

    # Each weighting gets its own (batch size, learning rate) sweep and keeps its best
    # run (lowest Frechet), so no weighting is penalised for shared settings.
    results, grid_rows = {}, []
    for wname in args.weights:
        print(f"\n=== weighting: {wname} ===", flush=True)
        for bs in args.batch_size_grid:
            for lr in args.lr_grid:
                print(f"  --- bs {bs}  lr {lr:.0e} ---", flush=True)
                torch.manual_seed(args.seed)
                model = UNet(sde, space="y" if wname == "yspace" else "x",
                             y_mean=y_mean, y_std=y_std).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=lr)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)
                stats = {"nonfinite": 0.0, "clipped": 0.0, "count": 0}
                hist = []
                for it in trange(1, args.iters + 1):
                    idx = torch.randint(0, y_train.shape[0], (bs,), device=device)
                    loss_fn = dsm_loss_literal
                    loss = loss_fn(model, y_train[idx], sde, wname, stats=stats)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    hist.append(loss.item())
                    if it % max(1, args.iters // 5) == 0:
                        print(f"    iter {it:6d}/{args.iters}  "
                              f"loss {np.mean(hist[-200:]):.4e}", flush=True)
                n = max(stats["count"], 1)
                clipped, nonfinite = stats["clipped"] / n, stats["nonfinite"] / n
                if clipped or nonfinite:
                    print(f"    clipped {clipped:.4f}  nonfinite {nonfinite:.4f}  <- this "
                          f"weighting was not fully trained on its own objective",
                          flush=True)

                x = pc_sampler(model, sde, args.n_samples, shape, device, y_mean,
                               steps=args.sample_steps)
                imgs = to_image(x, args.shift)
                fd, ent = frechet(clf, imgs, real), class_entropy(clf, imgs)
                r = dict(fd=fd, entropy=ent, loss=float(np.mean(hist[-200:])),
                         nonfinite=nonfinite, clamped=clipped, bs=bs, lr=lr)
                grid_rows.append((wname, r))
                print(f"    Frechet {fd:.4f}   class entropy {ent:.3f} / {np.log(10):.3f}",
                      flush=True)
                grid(imgs, os.path.join(args.outdir,
                                        f"samples_{wname}_bs{bs}_lr{lr:.0e}.png"),
                     f"{wname}, bs {bs}, lr {lr:.0e}  (FD {fd:.2f})")
                if wname not in results or fd < results[wname]["fd"]:
                    results[wname] = r
        print(f"    best: bs {results[wname]['bs']}, lr {results[wname]['lr']:.0e}, "
              f"Frechet {results[wname]['fd']:.4f}", flush=True)

    with open(os.path.join(args.outdir, "ablation_bs_lr.csv"), "w") as f:
        f.write("weighting,batch_size,lr,final_loss,frechet,entropy,clamped,nonfinite\n")
        for w, r in grid_rows:
            f.write(f"{w},{r['bs']},{r['lr']:g},{r['loss']:.6e},{r['fd']:.6g},"
                    f"{r['entropy']:.6f},{r['clamped']:.6f},{r['nonfinite']:.6f}\n")

    print("\n" + "=" * 87)
    print("Ablation over batch size x learning rate (Frechet; lower is better)")
    print("=" * 87)
    lookup = {(w, r["bs"], r["lr"]): r["fd"] for w, r in grid_rows}
    for wname in args.weights:
        print(f"\n{wname}")
        print("bs \\ lr".ljust(10) + "".join(f"{lr:>11.0e}" for lr in args.lr_grid))
        for bs in args.batch_size_grid:
            print(f"{bs:<10d}" + "".join(f"{lookup[(wname, bs, lr)]:>11.3f}"
                                         for lr in args.lr_grid))

    print("\n" + "=" * 87)
    print(f"{'weighting':<14s}{'best bs':>8s}{'best lr':>9s}{'final loss':>13s}"
          f"{'Frechet':>11s}{'vs floor':>11s}{'entropy':>10s}{'clamped':>10s}")
    print("=" * 87)
    for w in args.weights:
        r = results[w]
        print(f"{w:<14s}{r['bs']:>8d}{r['lr']:>9.0e}{r['loss']:>13.4e}{r['fd']:>11.3f}"
              f"{r['fd'] / fd_floor:>10.1f}x{r['entropy']:>10.3f}{r['clamped']:>10.4f}")
    print(f"{'real data':<14s}{'-':>8s}{'-':>9s}{'-':>13s}{fd_floor:>11.3f}{1.0:>10.1f}x"
          f"{class_entropy(clf, real):>10.3f}{'-':>10s}")
    print(f"\nsaved to {os.path.abspath(args.outdir)}/", flush=True)


if __name__ == "__main__":
    main()
