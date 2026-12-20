"""Lognormal (multiplicative) diffusion on the Swiss roll: the 2-D weighting test.

Kernel, the R-factor reduction and the sampler all live in lognormal_common.py.
The Swiss roll is shifted into the positive orthant so that ln x is defined.

Because y = ln x turns this into the ordinary Gaussian VE diffusion, the 'yspace'
run (plain Gaussian DSM on y, samples exponentiated) is a known-correct reference,
and the first-order weighting sigma_t^2 x_t^2 is predicted to match it exactly.

Usage:
    python lognormal_swissroll.py                    # all four, plots + metrics
    python lognormal_swissroll.py --weights approx_xt yspace
"""

import argparse
import os
from tqdm import trange

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from lognormal_common import (WEIGHTS, LogNormalVESDE, ScoreModelMixin, TimeEmbed,
                              dsm_loss_literal, pc_sampler, set_data_moments,
                              verify_reduction)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def swiss_roll(n, noise=0.05, shift=1.6, rng=None):
    rng = rng or np.random.default_rng(0)
    t = 1.5 * np.pi * (1.0 + 2.0 * rng.random(n))
    data = np.stack([t * np.cos(t), t * np.sin(t)], axis=1) / 10.0
    data += noise * rng.standard_normal(data.shape)
    data += shift                      # min coordinate ~ 0.36, so x > 0 strictly
    return data.astype(np.float64)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ScoreNet(nn.Module, ScoreModelMixin):
    """Predicts f from the log-space state. Identical trunk for both spaces, so any
    difference in the results is attributable to the loss weight alone."""

    def __init__(self, sde, space="x", hidden=256, edim=128):
        super().__init__()
        self.sde, self.space = sde, space
        self.embed = TimeEmbed(edim)
        self.inp = nn.Linear(2, hidden)
        self.blocks = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
        self.film = nn.ModuleList([nn.Linear(edim, hidden) for _ in range(3)])
        self.out = nn.Linear(hidden, 2)
        self.act = nn.SiLU()

    def forward(self, y, t):
        e = self.embed(torch.log(self.sde.sigma(t)))
        h = self.act(self.inp(y))
        for block, film in zip(self.blocks, self.film):
            h = self.act(block(h) + film(e))
        return self.out(h)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def energy_distance(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = a[rng.choice(len(a), min(n, len(a)), replace=False)]
    b = b[rng.choice(len(b), min(n, len(b)), replace=False)]

    def mean_dist(u, v):
        return np.linalg.norm(u[:, None, :] - v[None, :, :], axis=-1).mean()

    return 2 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b)


def manifold_metrics(gen, real, n=3000, seed=0):
    """Energy distance is far too insensitive here: samples that fill the roll's
    convex hull as a featureless blob still score near the real-data floor. These
    nearest-neighbour statistics do detect a missing spiral.

    precision : median distance from a generated point to the nearest real point
    recall    : fraction of real points with a generated point within tol,
                tol = 3x the median real-to-real NN distance
    """
    rng = np.random.default_rng(seed)
    g = torch.from_numpy(gen[rng.choice(len(gen), min(n, len(gen)), replace=False)])
    r = torch.from_numpy(real[rng.choice(len(real), min(n, len(real)), replace=False)])
    d_gr = torch.cdist(g, r)
    d_rr = torch.cdist(r, r).fill_diagonal_(float("inf"))
    precision = d_gr.min(dim=1).values.median().item()
    tol = 3.0 * d_rr.min(dim=1).values.median().item()
    recall = (d_gr.min(dim=0).values < tol).double().mean().item()
    return precision, recall, tol


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def scatter(ax, pts, title, color="#3b6fd4", lim=None):
    ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.5, c=color, linewidths=0)
    ax.set_title(title, fontsize=10)
    if lim is not None:
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_forward(data, sde, outdir):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, t in zip(axes, [0.0, 0.25, 0.5, 0.75, 1.0]):
        sigma = sde.sigma(t)
        noisy = data * np.exp(sigma * np.random.randn(*data.shape))
        ax.scatter(noisy[:, 0], noisy[:, 1], s=2, alpha=0.4, c="#6b7280", linewidths=0)
        ax.set_title(f"t = {t:.2f},  sigma = {sigma:.3f}", fontsize=10)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Forward lognormal diffusion: x_t = x_0 exp(sigma(t) eps)  [log axes]",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "forward_process.png"), dpi=140)
    plt.close(fig)


def plot_comparison(data, samples, precisions, histories, outdir):
    names = list(samples.keys())
    lim = (data.min() - 0.2, data.max() + 0.2)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(3.4 * (len(names) + 1), 3.6))
    scatter(axes[0], data[:3000], "Data (shifted Swiss roll)", "#111827", lim)
    for ax, name in zip(axes[1:], names):
        scatter(ax, samples[name], f"{name}\nprecision {precisions[name]:.4f}",
                "#3b6fd4" if name != "none" else "#c2410c", lim)
    fig.suptitle("Lognormal diffusion on the Swiss roll: effect of the DSM weighting",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "weighting_comparison.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, h in histories.items():
        ax.plot(np.convolve(h, np.ones(200) / 200, mode="valid"), label=name)
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_title("DSM loss (200-iter moving average)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "loss_curves.png"), dpi=140)
    plt.close(fig)


def plot_reverse(traj, outdir):
    idx = np.linspace(0, len(traj) - 1, 6).astype(int)
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.2))
    for ax, k in zip(axes, idx):
        ax.scatter(traj[k][:, 0], traj[k][:, 1], s=2, alpha=0.4, c="#3b6fd4",
                   linewidths=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"reverse step {k}/{len(traj) - 1}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Reverse lognormal diffusion (noise -> data)  [log axes]", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "reverse_process.png"), dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", default=WEIGHTS, choices=WEIGHTS)
    p.add_argument("--n-data", type=int, default=20000)
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--batch-size-grid", type=int, nargs="+", default=[32, 128, 1024])
    p.add_argument("--lr-grid", type=float, nargs="+", default=[2e-3, 2e-4, 2e-5])
    p.add_argument("--sigma-min", type=float, default=0.01)
    p.add_argument("--sigma-max", type=float, default=3.0)
    p.add_argument("--n-samples", type=int, default=5000)
    p.add_argument("--sample-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=str, default="outputs_lognormal")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(torch.float64)
    print(f"device: {device}", flush=True)

    rng = np.random.default_rng(args.seed)
    data_np = swiss_roll(args.n_data, rng=rng)
    held_out = swiss_roll(args.n_samples, rng=np.random.default_rng(args.seed + 999))
    print(f"data range: [{data_np.min():.3f}, {data_np.max():.3f}]  (must be > 0)")

    sde = LogNormalVESDE(args.sigma_min, args.sigma_max)
    verify_reduction(sde)
    y_train = torch.from_numpy(np.log(data_np)).to(device)
    set_data_moments(torch.exp(y_train))   # for the t-only weights fisher_t / meanw_t
    y_mean = y_train.mean(dim=0)
    plot_forward(data_np, sde, args.outdir)

    # Each weighting gets its own (batch size, learning rate) sweep and keeps its best
    # run, so the badly conditioned objectives are not penalised for shared settings.
    samples, energies, histories, best_lr, best_bs = {}, {}, {}, {}, {}
    grid = []   # one row per (wname, batch_size, lr) for the ablation table
    precisions, recalls = {}, {}
    traj_ref = None
    for wname in args.weights:
        print(f"\n=== weighting: {wname} ===", flush=True)
        for bs in args.batch_size_grid:
            for lr in args.lr_grid:
                torch.manual_seed(args.seed)
                model = ScoreNet(sde, space="y" if wname == "yspace" else "x").to(device)
                opt = torch.optim.Adam(model.parameters(), lr=lr)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)
                hist = []
                for _ in trange(args.iters):
                    idx = torch.randint(0, y_train.shape[0], (bs,), device=device)
                    loss = dsm_loss_literal(model, y_train[idx], sde, wname)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    hist.append(loss.item())

                s = pc_sampler(model, sde, args.n_samples, (2,), device, y_mean,
                               steps=args.sample_steps,
                               dtype=torch.float64).cpu().numpy()
                e = energy_distance(s, held_out)
                prec, rec, _ = manifold_metrics(s, held_out)
                final_loss = np.mean(hist[-200:])
                grid.append((wname, bs, lr, final_loss, e, prec, rec))
                print(f"    bs {bs:<5d} lr {lr:.0e}  final loss {final_loss:.4e}  "
                      f"energy {e:.5g}  precision {prec:.4f}  recall {rec:.3f}",
                      flush=True)
                # selection on precision: it is the metric that distinguishes a spiral
                # from a blob, which energy distance provably does not
                if wname not in precisions or prec < precisions[wname]:
                    energies[wname], samples[wname] = e, s
                    precisions[wname], recalls[wname] = prec, rec
                    histories[wname], best_lr[wname], best_bs[wname] = hist, lr, bs
                    if wname == "approx_xt":
                        _, traj_ref = pc_sampler(model, sde, args.n_samples, (2,), device,
                                                 y_mean, steps=args.sample_steps,
                                                 dtype=torch.float64, keep_trajectory=True)
        print(f"    best: bs {best_bs[wname]}, lr {best_lr[wname]:.0e}, "
              f"precision {precisions[wname]:.4f}", flush=True)

    ref = swiss_roll(args.n_samples, rng=np.random.default_rng(args.seed + 1))
    base_e = energy_distance(ref, held_out)
    base_p, base_r, tol = manifold_metrics(ref, held_out)

    plot_comparison(data_np, samples, precisions, histories, args.outdir)
    if traj_ref is not None:
        plot_reverse(traj_ref, args.outdir)
    np.savez(os.path.join(args.outdir, "samples.npz"), data=data_np,
             held_out=held_out, **{f"gen_{k}": v for k, v in samples.items()})
    with open(os.path.join(args.outdir, "ablation_bs_lr.csv"), "w") as f:
        f.write("weighting,batch_size,lr,final_loss,energy,precision,recall\n")
        for row in grid:
            f.write("{},{},{:g},{:.6e},{:.6g},{:.6f},{:.6f}\n".format(*row))

    print("\n" + "=" * 83)
    print("Ablation over batch size x learning rate (precision; lower is better)")
    print("=" * 83)
    lookup = {(w, bs, lr): prec for w, bs, lr, _, _, prec, _ in grid}
    for wname in args.weights:
        print(f"\n{wname}")
        print("bs \\ lr".ljust(10) + "".join(f"{lr:>11.0e}" for lr in args.lr_grid))
        for bs in args.batch_size_grid:
            print(f"{bs:<10d}" + "".join(f"{lookup[(wname, bs, lr)]:>11.4f}"
                                         for lr in args.lr_grid))

    print("\n" + "=" * 83)
    print(f"{'weighting':<14s}{'best bs':>9s}{'best lr':>10s}{'energy':>12s}"
          f"{'precision':>13s}{'recall':>10s}{'vs floor':>12s}")
    print("=" * 83)
    for wname in args.weights:
        print(f"{wname:<14s}{best_bs[wname]:>9d}{best_lr[wname]:>10.0e}"
              f"{energies[wname]:>12.4g}"
              f"{precisions[wname]:>13.4f}{recalls[wname]:>10.3f}"
              f"{precisions[wname] / base_p:>11.2f}x")
    print(f"{'real data':<14s}{'-':>9s}{'-':>10s}{base_e:>12.4g}{base_p:>13.4f}"
          f"{base_r:>10.3f}{1.0:>11.2f}x")
    print(f"\n(precision = median distance to nearest real point; "
          f"recall tolerance = {tol:.4f})")
    print(f"saved to {os.path.abspath(args.outdir)}/", flush=True)


if __name__ == "__main__":
    main()
