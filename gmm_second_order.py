"""Second-order denoising score matching on a 1D Gaussian mixture (paper Fig. 2).

Data (Appendix A.1.2):
    p(x0) = 0.3258 N(0, 0.5063^2) + 0.3316 N(2, 0.7782^2) + 0.3426 N(4, 0.0985^2)
Perturbation x_t = x0 + sigma z, so p_t is a GMM with variances s_k^2 + sigma^2.

A single sigma-conditioned network s2_theta(x_t, sigma) is trained with the
second-order DSM target of Theorem 3.4,
    h2 = s1(x_t|x0)^2 - s1(x_t|x0) s1(x_t) + s2(x_t|x0),
    s1(x_t|x0) = (x0 - x_t) / sigma^2,  s2(x_t|x0) = -1 / sigma^2,
where s1(x_t) is the analytic first-order marginal score. Weightings:
    none    lambda = 1
    approx  lambda = sigma^4                        (inverse 2nd-order Fisher, Lemma 3.14)
    ideal   lambda = Var_{x0|x_t}(h2)^-1            (Godambe, Lemma 3.12),
            replaced by sigma^4 when lambda / sigma^4 > clamp (Appendix A, eq. 29)

All (weighting, seed) models are trained together as one batched ensemble so the
whole experiment is a single light GPU process. Each seed has its own data stream,
shared across weightings (common random numbers). Evaluation: MAPE of s2_theta
against the analytic s2 at fixed noise levels on held-out x_t ~ p_t.

Usage:
    python gmm_second_order.py                     # 250k iters, 3 seeds
    python gmm_second_order.py --iters 5000 --seeds 0   # smoke test
    python gmm_second_order.py --lr 1e-3 2e-4 5e-5 --batch-size 32 128 512   # lr x batch grid
"""

import argparse
import csv
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

WEIGHTS = ["none", "approx", "ideal"]
EVAL_SIGMAS = [0.0033, 0.0355, 0.4280, 4.6259, 50.0]

PI = [0.3258, 0.3316, 0.3426]
MU = [0.0, 2.0, 4.0]
STD = [0.5063, 0.7782, 0.0985]


# --------------------------------------------------------------------------- #
# Analytic GMM quantities (float64)
# --------------------------------------------------------------------------- #
class GMM1D:
    def __init__(self, device):
        kw = dict(dtype=torch.float64, device=device)
        self.pi = torch.tensor(PI, **kw)
        self.mu = torch.tensor(MU, **kw)
        self.var = torch.tensor(STD, **kw) ** 2

    def sample(self, shape, gen):
        k = torch.multinomial(self.pi, int(np.prod(shape)), replacement=True, generator=gen)
        z = torch.randn(k.shape, dtype=torch.float64, device=k.device, generator=gen)
        return (self.mu[k] + self.var[k].sqrt() * z).reshape(shape)

    def _resp(self, xt, sigma):
        """Responsibilities of p_t's components, and their variances S_k."""
        S = self.var + sigma[..., None] ** 2
        logp = torch.log(self.pi) - 0.5 * torch.log(2 * np.pi * S) \
            - 0.5 * (xt[..., None] - self.mu) ** 2 / S
        return torch.softmax(logp, dim=-1), S

    def scores(self, xt, sigma):
        """Marginal first- and second-order scores of p_t."""
        r, S = self._resp(xt, sigma)
        g = -(xt[..., None] - self.mu) / S
        s1 = (r * g).sum(-1)
        s2 = (r * (g ** 2 - 1.0 / S)).sum(-1) - s1 ** 2
        return s1, s2

    def h2_var(self, xt, sigma):
        """Var_{x0|xt}(h2). With b = a - s1, a = (x0 - xt)/sigma^2 (posterior mean 0),
        h2 + 1/sigma^2 = s1 b + b^2, so Var = s1^2 E b^2 + 2 s1 E b^3 + E b^4 - (E b^2)^2.
        The posterior is a GMM, so the moments of b come in closed form."""
        r, S = self._resp(xt, sigma)
        s1, _ = self.scores(xt, sigma)
        sig2 = sigma[..., None] ** 2
        m = (self.var * xt[..., None] + sig2 * self.mu) / S      # posterior comp. means
        v = self.var * sig2 / S                                  # posterior comp. vars
        c = (m - xt[..., None]) / sig2 - s1[..., None]           # centred means of b
        u = v / sig2 ** 2                                        # vars of b
        e2 = (r * (c ** 2 + u)).sum(-1)
        e3 = (r * (c ** 3 + 3 * c * u)).sum(-1)
        e4 = (r * (c ** 4 + 6 * c ** 2 * u + 3 * u ** 2)).sum(-1)
        return s1 ** 2 * e2 + 2 * s1 * e3 + e4 - e2 ** 2


def selfcheck(gmm, device, n_mc=400000):
    """Compare analytic Var(h2|xt) and E[h2|xt] = s2 against posterior Monte Carlo."""
    gen = torch.Generator(device=device).manual_seed(123)
    print("self-check (analytic vs Monte Carlo over the posterior x0|xt):")
    for sigma_v in [0.0355, 0.428, 4.6259]:
        for xt_v in [-0.5, 1.0, 3.0, 4.0]:
            xt = torch.tensor(xt_v, dtype=torch.float64, device=device)
            sigma = torch.tensor(sigma_v, dtype=torch.float64, device=device)
            # importance-resample x0 ~ p(x0|xt) from the prior
            x0 = gmm.sample((n_mc,), gen)
            logw = -0.5 * (xt - x0) ** 2 / sigma ** 2
            w = torch.softmax(logw, 0)
            s1, s2 = gmm.scores(xt, sigma)
            a = (x0 - xt) / sigma ** 2
            h2 = a * a - a * s1 - 1.0 / sigma ** 2
            mean_mc = (w * h2).sum()
            var_mc = (w * (h2 - mean_mc) ** 2).sum()
            ess = 1.0 / (w ** 2).sum()
            print(f"  sigma={sigma_v:<7} xt={xt_v:<5} E[h2]: mc {mean_mc.item():+.4e} "
                  f"analytic s2 {s2.item():+.4e} | Var: mc {var_mc.item():.4e} "
                  f"analytic {gmm.h2_var(xt, sigma).item():.4e}  (ESS {ess.item():.0f})")


# --------------------------------------------------------------------------- #
# Batched ensemble network
# --------------------------------------------------------------------------- #
class BLinear(nn.Module):
    """M independent linear layers applied to x of shape (M, B, in)."""

    def __init__(self, m, d_in, d_out):
        super().__init__()
        bound = 1.0 / np.sqrt(d_in)
        self.w = nn.Parameter(torch.empty(m, d_in, d_out).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(m, 1, d_out).uniform_(-bound, bound))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.w)


class Ensemble2ndScore(nn.Module):
    """Encoder (2x128) / decoder (2x256) MLP in the style of Lu et al. (2022).

    Output parameterisation:
      "scaled": s2 = net / (sigma^2 + data_var), O(1) at every noise level and its
                error is not amplified at small sigma (s2 stays bounded as sigma -> 0).
      "lu":     s2 = (net - 1) / sigma^2 (Lu et al.), net predicts Var(x0|xt)/sigma^2;
                network error is amplified by 1/sigma^2 at small noise.
    Input is preconditioned by 1/sqrt(sigma^2 + data_var)."""

    def __init__(self, m, data_mean, data_var, param="scaled", n_fourier=32):
        super().__init__()
        self.data_mean, self.data_var, self.param = data_mean, data_var, param
        self.register_buffer("freq", torch.randn(n_fourier) * 4.0)
        self.enc = nn.ModuleList([BLinear(m, 1, 128), BLinear(m, 128, 128)])
        self.temb = BLinear(m, 2 * n_fourier, 128)
        self.dec = nn.ModuleList([BLinear(m, 256, 256), BLinear(m, 256, 256),
                                  BLinear(m, 256, 1)])
        self.act = nn.SiLU()

    def forward(self, xt, sigma):
        """xt, sigma: (M, B) float32 -> s2 estimate (M, B)."""
        x = ((xt - self.data_mean) / torch.sqrt(sigma ** 2 + self.data_var))[..., None]
        proj = torch.log(sigma)[..., None] / 4.0 * self.freq * 2 * np.pi
        emb = self.temb(torch.cat([torch.sin(proj), torch.cos(proj)], -1))
        h = self.act(self.enc[0](x))
        h = self.enc[1](h)
        h = torch.cat([h, emb], -1)
        h = self.act(self.dec[0](self.act(h)))
        h = self.act(self.dec[1](h))
        out = self.dec[2](h)[..., 0]
        if self.param == "lu":
            return (out - 1.0) / sigma ** 2
        return out / (sigma ** 2 + self.data_var)


# --------------------------------------------------------------------------- #
# Weights, loss, eval
# --------------------------------------------------------------------------- #
def weighting(name, gmm, xt, sigma, clamp):
    """Per-sample lambda (float64). xt, sigma: (B,)."""
    if name == "none":
        return torch.ones_like(xt)
    approx = sigma ** 4
    if name == "approx":
        return approx
    w = 1.0 / gmm.h2_var(xt, sigma).clamp_min(1e-300)
    return torch.where(w / approx > clamp, approx, w)


@torch.no_grad()
def make_eval_set(gmm, sigmas, n, device):
    gen = torch.Generator(device=device).manual_seed(999)
    out = []
    for s in sigmas:
        x0 = gmm.sample((n,), gen)
        xt = x0 + s * torch.randn(n, dtype=torch.float64, device=device, generator=gen)
        sig = torch.full_like(xt, s)
        _, s2 = gmm.scores(xt, sig)
        out.append((xt.float(), sig.float(), s2))
    return out


@torch.no_grad()
def evaluate(model, eval_set, m, max_elems=2 ** 18):
    """Returns arrays (M, n_sigma) of MAPE (%) and relative MSE. Evaluation points are
    processed in chunks so that M x chunk stays below max_elems (each element carries a
    256-wide hidden activation, so this bounds a layer to ~270 MB)."""
    mape, rmse = [], []
    chunk = max(1, max_elems // m)
    for xt, sig, s2 in eval_set:
        pred = torch.cat([model(xt[i:i + chunk].expand(m, -1), sig[i:i + chunk].expand(m, -1))
                          for i in range(0, len(xt), chunk)], 1).double()
        err = pred - s2
        mape.append((100 * (err.abs() / s2.abs()).mean(1)).cpu().numpy())
        rmse.append(((err ** 2).mean(1) / (s2 ** 2).mean()).cpu().numpy())
    return np.stack(mape, 1), np.stack(rmse, 1)


# --------------------------------------------------------------------------- #
# Per-model Adam
# --------------------------------------------------------------------------- #
class EnsembleAdam:
    """Adam where every parameter has a leading model dim M and model i uses lr[i].
    Each model's update is identical to torch.optim.Adam with its own lr."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            m.mul_(self.b1).add_(p.grad, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(p.grad, p.grad, value=1 - self.b2)
            lr = self.lr.view(-1, *([1] * (p.dim() - 1)))
            p.sub_(lr / c1 * m / ((v / c2).sqrt() + self.eps))


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
COLORS = {"none": "tab:blue", "approx": "tab:green", "ideal": "tab:orange"}
LABELS = {"none": "No Weight", "approx": "Approximation", "ideal": "Ideal Weight"}


def plot_curves(iters, metric, models, sigmas, ylabel, path, title=None):
    """metric: (n_eval, M, n_sigma); models: list of (weighting, ...). Mean over
    the models sharing a weighting (seeds), min/max band."""
    fig, axes = plt.subplots(1, len(sigmas), figsize=(4 * len(sigmas), 3.4))
    x = np.asarray(iters) / 1000
    for j, (ax, s) in enumerate(zip(axes, sigmas)):
        for w in WEIGHTS:
            idx = [i for i, mod in enumerate(models) if mod[0] == w]
            if not idx:
                continue
            y = np.log(metric[:, idx, j])
            ax.plot(x, y.mean(1), color=COLORS[w], lw=1.2, label=LABELS[w])
            if len(idx) > 1:
                ax.fill_between(x, y.min(1), y.max(1), color=COLORS[w], alpha=0.2, lw=0)
        ax.set_title(f"Noise Level: {s:.4f}")
        ax.set_xlabel("Iterations(k)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summarize(iters, mapes, models, weights, lrs, bss, outdir):
    """Final error = mean log(MAPE) over the last 20% of evals; instability = std of
    log(MAPE) over the last 50% of evals. Both averaged over seeds."""
    logm = np.log(np.stack(mapes))                       # (n_eval, M, n_sigma)
    n = logm.shape[0]
    final = logm[-max(1, n // 5):].mean(0)
    unstable = logm[-max(2, n // 2):].std(0)
    rows = []
    for w in weights:
        for lr in lrs:
            for bs in bss:
                idx = [i for i, mod in enumerate(models) if mod[0] == w and mod[2] == lr and mod[3] == bs]
                for j, sv in enumerate(EVAL_SIGMAS):
                    rows.append([w, lr, bs, sv, final[idx, j].mean(), final[idx, j].std(),
                                 unstable[idx, j].mean()])
    with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["weighting", "lr", "batch_size", "sigma", "final_log_mape",
                     "final_log_mape_seed_std", "late_log_mape_std"])
        for r in rows:
            wr.writerow(r[:4] + [f"{v:.4f}" for v in r[4:]])
    if len(lrs) * len(bss) == 1:
        return
    for col, name in [(4, "final_log_mape"), (6, "late_log_mape_std")]:
        fig, axes = plt.subplots(len(weights), len(EVAL_SIGMAS),
                                 figsize=(3.2 * len(EVAL_SIGMAS), 2.8 * len(weights)), squeeze=False)
        for j, sv in enumerate(EVAL_SIGMAS):
            vals = {w: np.array([[next(r[col] for r in rows if r[0] == w and r[1] == lr
                                       and r[2] == bs and r[3] == sv) for bs in bss] for lr in lrs])
                    for w in weights}
            vmin = min(v.min() for v in vals.values())
            vmax = max(v.max() for v in vals.values())
            for i, w in enumerate(weights):
                ax = axes[i, j]
                ax.imshow(vals[w], cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
                for a in range(len(lrs)):
                    for b in range(len(bss)):
                        ax.text(b, a, f"{vals[w][a, b]:.2f}", ha="center", va="center",
                                color="white", fontsize=8)
                ax.set_xticks(range(len(bss)))
                ax.set_xticklabels(bss)
                ax.set_yticks(range(len(lrs)))
                ax.set_yticklabels([f"{lr:g}" for lr in lrs])
                if i == 0:
                    ax.set_title(f"sigma = {sv:g}")
                if i == len(weights) - 1:
                    ax.set_xlabel("batch size")
                if j == 0:
                    ax.set_ylabel(f"{LABELS[w]}\nlr")
        fig.suptitle(f"{name} (shared colour scale per column, lower is better)")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"{name}_grid.png"), dpi=140)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", default=WEIGHTS, choices=WEIGHTS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--iters", type=int, default=250000)
    p.add_argument("--batch-size", type=int, nargs="+", default=[512],
                   help="one or more batch sizes; several values train a grid")
    p.add_argument("--lr", type=float, nargs="+", default=[2e-4],
                   help="one or more learning rates; several values train a grid")
    p.add_argument("--sigma-min", type=float, default=0.0033)
    p.add_argument("--sigma-max", type=float, default=50.0)
    p.add_argument("--param", choices=["scaled", "lu"], default="scaled",
                   help="output parameterisation of the score network")
    p.add_argument("--clamp", type=float, default=5.0,
                   help="ideal weight falls back to sigma^4 when W/sigma^4 exceeds this")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--n-eval", type=int, default=10000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--no-selfcheck", action="store_true")
    p.add_argument("--outdir", type=str,
                   default="/mnt/storage/fast/diffusion_analysis/output/gmm_second_order")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    gmm = GMM1D(device)
    if not args.no_selfcheck:
        selfcheck(gmm, device)

    # One ensemble member per (weighting, seed, lr, batch size).
    models = [(w, s, lr, bs) for w in args.weights for s in args.seeds
              for lr in args.lr for bs in args.batch_size]
    m = len(models)
    b_max = max(args.batch_size)
    seed_row = torch.tensor([args.seeds.index(mod[1]) for mod in models], device=device)
    # Smaller batches use the first bs samples of the shared b_max-sized draw.
    bs_vec = torch.tensor([mod[3] for mod in models], device=device, dtype=torch.float32)
    mask = (torch.arange(b_max, device=device)[None, :] < bs_vec[:, None]).float()
    torch.manual_seed(args.seeds[0])
    data_mean = float((gmm.pi * gmm.mu).sum())
    data_var = float((gmm.pi * (gmm.var + gmm.mu ** 2)).sum()) - data_mean ** 2
    model = Ensemble2ndScore(m, data_mean, data_var, args.param).to(device)
    opt = EnsembleAdam(model.parameters(),
                       torch.tensor([mod[2] for mod in models], device=device))
    gens = [torch.Generator(device=device).manual_seed(1000 + s) for s in args.seeds]
    eval_set = make_eval_set(gmm, EVAL_SIGMAS, args.n_eval, device)
    log_lo, log_hi = np.log(args.sigma_min), np.log(args.sigma_max)
    configs = [(lr, bs) for lr in args.lr for bs in args.batch_size]

    csv_path = os.path.join(args.outdir, "metrics.csv")
    fcsv = open(csv_path, "w", newline="")
    writer = csv.writer(fcsv)
    writer.writerow(["iter", "weighting", "seed", "lr", "batch_size", "sigma", "mape",
                     "rel_mse", "train_loss"])
    eval_iters, mapes, rmses = [], [], []
    loss_acc = torch.zeros(m, device=device)
    n_acc = 0
    t0 = time.time()

    def save_curves(final=False):
        mp = np.stack(mapes)
        rm = np.stack(rmses)
        for lr, bs in configs:
            idx = [i for i, mod in enumerate(models) if mod[2] == lr and mod[3] == bs]
            tag = "" if len(configs) == 1 else f"_lr{lr:g}_bs{bs}"
            title = None if len(configs) == 1 else f"lr={lr:g}, batch={bs}"
            plot_curves(eval_iters, mp[:, idx], [models[i] for i in idx], EVAL_SIGMAS,
                        "log(MAPE)", os.path.join(args.outdir, f"log_mape{tag}.png"), title)
            if final:
                plot_curves(eval_iters, rm[:, idx], [models[i] for i in idx], EVAL_SIGMAS,
                            "log(rel. MSE)", os.path.join(args.outdir, f"log_rel_mse{tag}.png"),
                            title)
        summarize(eval_iters, mapes, models, args.weights, args.lr, args.batch_size, args.outdir)

    for it in range(1, args.iters + 1):
        # One independent data stream per seed, shared across weightings and configs.
        xs, ss, hs, ls = [], [], [], []
        for g in gens:
            x0 = gmm.sample((b_max,), g)
            u = torch.rand(b_max, dtype=torch.float64, device=device, generator=g)
            sigma = torch.exp(log_lo + (log_hi - log_lo) * u)
            z = torch.randn(b_max, dtype=torch.float64, device=device, generator=g)
            xt = x0 + sigma * z
            s1, _ = gmm.scores(xt, sigma)
            a = (x0 - xt) / sigma ** 2
            h2 = a * a - a * s1 - 1.0 / sigma ** 2
            xs.append(xt), ss.append(sigma), hs.append(h2)
            ls.append({w: weighting(w, gmm, xt, sigma, args.clamp) for w in args.weights})
        xt = torch.stack(xs)[seed_row]
        sigma = torch.stack(ss)[seed_row]
        h2 = torch.stack(hs)[seed_row]
        lam = torch.stack([ls[args.seeds.index(mod[1])][mod[0]] for mod in models])

        pred = model(xt.float(), sigma.float())
        per_model = (mask * lam.float() * (pred - h2.float()) ** 2).sum(1) / bs_vec
        opt.zero_grad()
        per_model.sum().backward()      # parameters are disjoint per model
        opt.step()
        loss_acc += per_model.detach()
        n_acc += 1

        if it % args.eval_every == 0 or it == 1:
            mape, rmse = evaluate(model, eval_set, m)
            train_loss = (loss_acc / n_acc).cpu().numpy()
            loss_acc.zero_()
            n_acc = 0
            eval_iters.append(it), mapes.append(mape), rmses.append(rmse)
            for i, (w, s, lr, bs) in enumerate(models):
                for j, sv in enumerate(EVAL_SIGMAS):
                    writer.writerow([it, w, s, lr, bs, sv, f"{mape[i, j]:.6g}",
                                     f"{rmse[i, j]:.6g}", f"{train_loss[i]:.6g}"])
            fcsv.flush()
            if it % (args.eval_every * 10) == 0 or it == 1:
                print(f"iter {it:7d}/{args.iters}  {time.time() - t0:7.0f}s", flush=True)
                for lr, bs in configs:
                    summ = "  ".join(
                        f"{w}:" + ",".join(
                            f"{np.log(mape[[k for k, mod in enumerate(models) if mod[0] == w and mod[2] == lr and mod[3] == bs], j]).mean():.2f}"
                            for j in range(len(EVAL_SIGMAS)))
                        for w in args.weights)
                    print(f"    lr={lr:<7g} bs={bs:<5d} log(MAPE) per sigma -> {summ}", flush=True)
                save_curves()

    fcsv.close()
    save_curves(final=True)
    torch.save({"state_dict": model.state_dict(), "models": models},
               os.path.join(args.outdir, "ensemble.pt"))
    print(f"saved to {args.outdir}/", flush=True)


if __name__ == "__main__":
    main()
