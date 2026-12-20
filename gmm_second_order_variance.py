"""Estimator variance of second-order DSM with a linear-in-parameters model.

Model: s2(x_t, sigma; theta) = psi(x_t, sigma) theta, where psi are cubic B-splines in
u = CDF_{p_sigma}(x_t) (tensored with B-splines in log sigma for the shared model),
divided by (sigma^2 + Var(x0)), the same output scaling as gmm_second_order.py.
The CDF transform makes the design uniform in u, so the basis is well conditioned. Fits are closed-form weighted least
squares, so the estimator theta_hat solving g_dsm(theta_hat) = 0 is exact.

Paired design (Theorem 3.7 / Lemma 3.10): on the same design {x_t, sigma} fit
    theta_SM  with the analytic target s2(x_t)          (no target noise)
    theta_DSM with the DSM target h2(x0, x_t)
Then theta_DSM - theta_SM = (Psi' L Psi)^-1 Psi' L (h2 - s2), whose covariance given
the design is exactly (Lemma 3.10 eq. 15 for a linear model)
    Cov = (Psi' L Psi)^-1 Psi' L Sigma L Psi (Psi' L Psi)^-1,  Sigma = diag Var(h2|x_t).
Empirically: keep the design fixed and redraw x0 ~ p(x0 | x_t) R times.

Setups
  fixed  one model per evaluation sigma (features of x_t only). Isolates the
         heteroscedasticity across x_t. Here approx = sigma^4 is a constant, so it
         gives exactly the same estimator as none.
  shared one model over log-uniform sigma in [sigma_min, sigma_max], as in training.
         Also reports the unconditional total error against theta*_W (the weighted
         score-matching optimum on a large reference sample) with fully resampled
         datasets, which adds misspecification and x_t-sampling variance.

Gradient panel (fixed setup, Lemma 3.16): per-sample DSM-noise gradient at theta*,
g = 2 lambda psi (s2 - h2). Raw tr Cov(g) depends on the overall scale of the weight;
the scale-free H^-1 Cov(g) H^-1 is the asymptotic parameter covariance.

Usage:
    python gmm_second_order_variance.py
    python gmm_second_order_variance.py --n-grid 1000 10000 --reps 100   # quicker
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

from gmm_second_order import EVAL_SIGMAS, GMM1D

WEIGHTS = ["none", "approx", "ideal", "ideal_clamped"]
COLORS = {"none": "tab:blue", "approx": "tab:green", "ideal": "tab:orange",
          "ideal_clamped": "tab:red"}
LABELS = {"none": "No Weight", "approx": "Approximation (sigma^4)",
          "ideal": "Ideal (unclamped)", "ideal_clamped": "Ideal (clamped, eq. 29)"}
LINESTYLES = {"none": "-", "approx": "--", "ideal": "-", "ideal_clamped": ":"}


# --------------------------------------------------------------------------- #
# GMM helpers
# --------------------------------------------------------------------------- #
def sample_design(gmm, n, sigma_fn, gen):
    """Joint draw (x0, x_t, sigma) with sigma = sigma_fn(n, gen)."""
    dev = gmm.mu.device
    x0 = gmm.sample((n,), gen)
    sigma = sigma_fn(n, gen)
    xt = x0 + sigma * torch.randn(n, dtype=torch.float64, device=dev, generator=gen)
    return x0, xt, sigma


def sample_posterior(gmm, xt, sigma, reps, gen):
    """x0 ~ p(x0 | x_t) exactly (the posterior is a GMM). Returns (N, reps)."""
    r, S = gmm._resp(xt, sigma)
    k = torch.multinomial(r, reps, replacement=True, generator=gen)
    sig2 = sigma[:, None] ** 2
    m = (gmm.var * xt[:, None] + sig2 * gmm.mu) / S
    v = gmm.var * sig2 / S
    z = torch.randn(k.shape, dtype=torch.float64, device=xt.device, generator=gen)
    return m.gather(1, k) + v.gather(1, k).sqrt() * z


def dsm_target(x0, xt, sigma, s1):
    """h2 = a^2 - a s1 - 1/sigma^2, a = (x0 - x_t)/sigma^2. Broadcasts over columns."""
    if x0.dim() == 2:
        xt, sigma, s1 = xt[:, None], sigma[:, None], s1[:, None]
    a = (x0 - xt) / sigma ** 2
    return a * a - a * s1 - 1.0 / sigma ** 2


def weights(name, gmm, xt, sigma, var_h2, clamp):
    if name == "none":
        return torch.ones_like(xt)
    approx = sigma ** 4
    if name == "approx":
        return approx
    w = 1.0 / var_h2
    if name == "ideal":
        return w
    return torch.where(w / approx > clamp, approx, w)


# --------------------------------------------------------------------------- #
# Features and weighted least squares
# --------------------------------------------------------------------------- #
def bspline(u, k):
    """k uniform cubic B-splines on [0, 1] (partition of unity there); u: (N,) -> (N, k)."""
    h = 1.0 / (k - 3)
    t = ((u[:, None] - (torch.arange(k, dtype=u.dtype, device=u.device) - 1) * h) / h).abs()
    return torch.where(t < 1, 2.0 / 3 - t ** 2 + 0.5 * t ** 3,
                       torch.where(t < 2, (2 - t) ** 3 / 6, torch.zeros_like(t)))


class Splines:
    """Cubic B-splines in u = CDF of p_sigma at x_t (so the design is uniform in u),
    tensored with B-splines in normalised log sigma when use_sigma; output divided by
    (sigma^2 + Var(x0)), the same scaling as the network."""

    def __init__(self, gmm, kx, ks, data_var, log_lo, log_hi, use_sigma):
        self.gmm, self.kx, self.ks, self.var = gmm, kx, ks, data_var
        self.log_lo, self.log_hi, self.use_sigma = log_lo, log_hi, use_sigma

    def __call__(self, x, sigma):
        S = self.gmm.var + sigma[:, None] ** 2
        u = (self.gmm.pi * 0.5 * (1 + torch.erf((x[:, None] - self.gmm.mu) / torch.sqrt(2 * S)))).sum(1)
        f = bspline(u.clamp(0, 1), self.kx)
        if self.use_sigma:
            us = ((torch.log(sigma) - self.log_lo) / (self.log_hi - self.log_lo)).clamp(0, 1)
            f = (f[:, :, None] * bspline(us, self.ks)[:, None, :]).reshape(len(x), -1)
        return f / (sigma ** 2 + self.var)[:, None]


class WLS:
    """theta = argmin sum_i lam_i (psi_i theta - y_i)^2 via Householder QR of the
    column-scaled sqrt(lam) Psi (rows sorted by weight, columns scaled to unit norm,
    for accuracy when weights span many orders of magnitude)."""

    def __init__(self, psi, lam):
        self.perm = torch.argsort(lam, descending=True)
        self.sl = lam[self.perm].sqrt()
        self.lam = lam[self.perm]
        A = self.sl[:, None] * psi[self.perm]
        self.d = A.norm(dim=0).clamp_min(1e-300)
        self.A = A / self.d
        self.Q, self.R = torch.linalg.qr(self.A)

    def _gram_inv(self, v):
        """(R'R)^-1 v in scaled coordinates."""
        y = torch.triangular_solve(v, self.R.T, upper=False)[0]
        return torch.triangular_solve(y, self.R, upper=True)[0]

    def ginv(self, v):
        """(Psi' L Psi)^-1 v, v: (P, k)."""
        return self._gram_inv(v / self.d[:, None]) / self.d[:, None]

    def solve(self, y):
        """y: (N,) or (N, k) in original row order -> theta (P,) or (P, k)."""
        y2 = y[self.perm] if y.dim() == 2 else y[self.perm][:, None]
        rhs = self.Q.T @ (self.sl[:, None] * y2)
        theta = torch.triangular_solve(rhs, self.R, upper=True)[0] / self.d[:, None]
        return theta if y.dim() == 2 else theta[:, 0]

    def sandwich_sqrt(self, v):
        """S with S S' = (Psi' L Psi)^-1 Psi' L diag(v) L Psi (Psi' L Psi)^-1 (eq. 15),
        v in original row order. A square-root factor keeps variances >= 0."""
        T = self._gram_inv(((self.lam * v[self.perm]).sqrt()[:, None] * self.A).T)  # (P, N)
        e, U = torch.linalg.eigh(T @ T.T)
        return (U * e.clamp_min(0).sqrt()) / self.d[:, None]


def fvar(psi_e, S):
    """diag(psi_e Cov psi_e') with Cov = S S'."""
    return ((psi_e @ S) ** 2).sum(1)


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def eval_sets(gmm, sigma, n_eval, n_grid, gen):
    dev = gmm.mu.device
    x0, xt, sig = sample_design(gmm, n_eval, lambda n, g: torch.full((n,), sigma, dtype=torch.float64, device=dev), gen)
    q = torch.quantile(xt, torch.tensor([0.005, 0.995], dtype=torch.float64, device=dev))
    grid = torch.linspace(q[0].item(), q[1].item(), n_grid, dtype=torch.float64, device=dev)
    return xt, grid


def conditional(gmm, feats, xt, sigma, wname, args, xe, gen):
    """Paired conditional analysis on a fixed design. Returns per-eval-point empirical
    and theoretical Var[s(x; theta_DSM) - s(x; theta_SM)] and the parameter-cov diagonals."""
    s1, s2 = gmm.scores(xt, sigma)
    vh = gmm.h2_var(xt, sigma)
    lam = weights(wname, gmm, xt, sigma, vh, args.clamp)
    psi = feats(xt, sigma)
    wls = WLS(psi, lam)
    th_sm = wls.solve(s2)
    diffs = []
    for chunk in range(0, args.reps, args.rep_chunk):
        r = min(args.rep_chunk, args.reps - chunk)
        x0 = sample_posterior(gmm, xt, sigma, r, gen)
        diffs.append(wls.solve(dsm_target(x0, xt, sigma, s1)) - th_sm[:, None])
    d = torch.cat(diffs, 1)                                  # (P, reps)
    S = wls.sandwich_sqrt(vh)
    # unbiasedness check: R |mean d|^2 / tr Cov ~ 1 when E[theta_DSM | design] = theta_SM
    out = {"mean_shift": (d.shape[1] * d.mean(1).pow(2).sum() / (S ** 2).sum()).item(),
           "cov_diag_emp": d.var(1).cpu().numpy(),
           "cov_diag_th": (S ** 2).sum(1).cpu().numpy(),
           # E |theta_DSM - theta_SM|^2 over the redraws: parameter error against the SM fit
           "msd_sm": d.pow(2).sum(0).mean().item()}
    for key, (x, sig) in xe.items():
        pe = feats(x, sig)
        out[f"var_emp_{key}"] = (pe @ d).var(1).cpu().numpy()
        out[f"var_th_{key}"] = fvar(pe, S).cpu().numpy()
        # score error against the true s2: bias^2 of the SM fit, and total error of the DSM fits
        _, s2x = gmm.scores(x, sig)
        f_sm = pe @ th_sm
        out[f"bias2_{key}"] = (f_sm - s2x).pow(2).cpu().numpy()
        out[f"mse_{key}"] = (f_sm[:, None] + pe @ d - s2x[:, None]).pow(2).mean(1).cpu().numpy()
    return out


def gradient_stats(gmm, feats, sigma_fn, wname, args, xe, gen):
    """DSM-noise part of the per-sample gradient at theta* (Lemma 3.10(i), 2nd term).
    raw  = tr Cov(g),           g = 2 lam psi (s2 - h2)
    norm = E_x Var[psi_e u],   u = H^-1 g, H = 2 E[lam psi psi']  (scale-free)."""
    x0, xt, sigma = sample_design(gmm, args.n_ref, sigma_fn, gen)
    s1, s2 = gmm.scores(xt, sigma)
    vh = gmm.h2_var(xt, sigma)
    lam = weights(wname, gmm, xt, sigma, vh, args.clamp)
    psi = feats(xt, sigma)
    raw_th = (4 * lam ** 2 * vh * (psi ** 2).sum(1)).mean().item()
    wls = WLS(psi, lam)
    S_n = wls.sandwich_sqrt(vh) * np.sqrt(args.n_ref)      # S S' = H^-1 Cov(g) H^-1
    pe = feats(*xe)
    norm_th = fvar(pe, S_n).mean().item()
    # empirical on fresh samples
    x0, xt, sigma = sample_design(gmm, args.n_grad, sigma_fn, gen)
    s1, s2 = gmm.scores(xt, sigma)
    vh = gmm.h2_var(xt, sigma)
    lam = weights(wname, gmm, xt, sigma, vh, args.clamp)
    psi = feats(xt, sigma)
    g = 2 * (lam * (s2 - dsm_target(x0, xt, sigma, s1)))[:, None] * psi   # (n, P)
    raw_emp = (g - g.mean(0)).pow(2).sum(1).mean().item()
    u = wls.ginv(g.T) * (args.n_ref / 2)                    # H^-1 g, H = 2 Psi'L Psi / n_ref
    norm_emp = (pe @ u).var(1).mean().item()
    return raw_th, raw_emp, norm_th, norm_emp


def unconditional(gmm, feats, sigma_fn, wname, args, xe_list, gen):
    """Total error of theta_DSM against theta*_W with fully resampled datasets.
    Theory: bias(x)^2 + diag(psi_e Cov_N psi_e'), Cov_N = G^-1 E[lam^2 (v + r^2) psi psi'] G^-1 / N."""
    _, xt, sigma = sample_design(gmm, args.n_ref, sigma_fn, gen)
    _, s2 = gmm.scores(xt, sigma)
    vh = gmm.h2_var(xt, sigma)
    lam = weights(wname, gmm, xt, sigma, vh, args.clamp)
    psi = feats(xt, sigma)
    wls = WLS(psi, lam)
    th_star = wls.solve(s2)
    resid = s2 - psi @ th_star
    S_unit = wls.sandwich_sqrt(vh + resid ** 2) * np.sqrt(args.n_ref)   # S S' = N Cov_N
    res = {}
    for key, (x, sig) in xe_list.items():
        _, s2e = gmm.scores(x, sig)
        pe = feats(x, sig)
        res[key] = {"bias2": ((pe @ th_star - s2e) ** 2).mean().item(),
                    "var_unit": fvar(pe, S_unit).mean().item(),
                    "s2_sq": (s2e ** 2).mean().item(), "mse_emp": {}, "var_emp": {}}
    for n in args.n_grid:
        preds = {key: [] for key in xe_list}
        for _ in range(args.reps_uncond):
            x0, xt, sigma = sample_design(gmm, n, sigma_fn, gen)
            s1, _ = gmm.scores(xt, sigma)
            vh = gmm.h2_var(xt, sigma)
            lam = weights(wname, gmm, xt, sigma, vh, args.clamp)
            th = WLS(feats(xt, sigma), lam).solve(dsm_target(x0, xt, sigma, s1))
            for key, (x, sig) in xe_list.items():
                preds[key].append(feats(x, sig) @ th)
        for key, (x, sig) in xe_list.items():
            _, s2e = gmm.scores(x, sig)
            P = torch.stack(preds[key], 1)                   # (Ne, reps)
            res[key]["mse_emp"][n] = ((P - s2e[:, None]) ** 2).mean().item()
            res[key]["var_emp"][n] = P.var(1).mean().item()
    return res


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_setup(results, args, title, path, uncond=None):
    sig_list = EVAL_SIGMAS
    nrow = 3 if uncond is not None else 2
    fig, axes = plt.subplots(nrow, len(sig_list), figsize=(4.2 * len(sig_list), 3.4 * nrow),
                             squeeze=False)
    n_band = args.n_grid[len(args.n_grid) // 2]
    for j, s in enumerate(sig_list):
        ax = axes[0, j]
        for w in args.weights:
            r = results[(s, w, n_band)]
            ax.plot(r["grid"], np.sqrt(r["var_th_grid"]), color=COLORS[w], ls=LINESTYLES[w],
                    lw=1.5, label=f"{LABELS[w]} theory")
            ax.plot(r["grid"][::6], np.sqrt(r["var_emp_grid"][::6]), "o", color=COLORS[w], ms=3,
                    alpha=0.7)
        ax.set_yscale("log")
        ax.set_title(f"sigma = {s:g}")
        ax.set_xlabel("x_t")
        if j == 0:
            ax.set_ylabel(f"std[s(x; theta_DSM) - s(x; theta_SM)]\nN = {n_band}")
        ax.grid(alpha=0.3)

        ax = axes[1, j]
        for w in args.weights:
            th = [results[(s, w, n)]["relvar_th"] for n in args.n_grid]
            em = [results[(s, w, n)]["relvar_emp"] for n in args.n_grid]
            ax.plot(args.n_grid, th, color=COLORS[w], ls=LINESTYLES[w], lw=1.5)
            ax.plot(args.n_grid, em, "o", color=COLORS[w], ms=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N (design size)")
        if j == 0:
            ax.set_ylabel("E_x Var / E_x s2^2\n(DSM-noise variance, line = theory)")
        ax.grid(alpha=0.3, which="both")

        if uncond is not None:
            ax = axes[2, j]
            for w in args.weights:
                u = uncond[w][s]
                th = [(u["bias2"] + u["var_unit"] / n) / u["s2_sq"] for n in args.n_grid]
                em = [u["mse_emp"][n] / u["s2_sq"] for n in args.n_grid]
                ax.plot(args.n_grid, th, color=COLORS[w], ls=LINESTYLES[w], lw=1.5)
                ax.plot(args.n_grid, em, "o", color=COLORS[w], ms=5)
                ax.axhline(u["bias2"] / u["s2_sq"], color=COLORS[w], lw=0.8, alpha=0.5, ls="-.")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("N (dataset size)")
            if j == 0:
                ax.set_ylabel("total rel. MSE vs true s2\n(dash-dot = bias^2 of theta*_W)")
            ax.grid(alpha=0.3, which="both")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_cov_check(all_results, args, path):
    fig, axes = plt.subplots(1, len(all_results), figsize=(5 * len(all_results), 4.6), squeeze=False)
    n_band = args.n_grid[len(args.n_grid) // 2]
    for ax, (name, results) in zip(axes[0], all_results.items()):
        lo, hi = np.inf, -np.inf
        for w in args.weights:
            th, em = [], []
            for s in EVAL_SIGMAS:
                r = results[(s, w, n_band)]
                th.append(r["cov_diag_th"])
                em.append(r["cov_diag_emp"])
            th, em = np.concatenate(th), np.concatenate(em)
            ax.loglog(th, em, ".", color=COLORS[w], ms=2, alpha=0.5, label=LABELS[w])
            lo, hi = min(lo, th.min(), em.min()), max(hi, th.max(), em.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel("theoretical Var(theta_j)  (eq. 15)")
        ax.set_ylabel(f"empirical Var(theta_j), {args.reps} reps")
        ax.set_title(f"{name}: parameter covariance diagonal, N = {n_band}")
        ax.legend(fontsize=7, markerscale=5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_param_variance(all_results, args, path):
    """Raw per-parameter variance Var_w(theta_j) for every weighting, theory (lines) vs
    empirical (dots). Parameters are ordered by their variance under sigma^4 weighting."""
    n_band = args.n_grid[len(args.n_grid) // 2]
    ref = "approx" if "approx" in args.weights else args.weights[0]
    panels = [(f"fixed sigma = {s:g}", s, "fixed") for s in EVAL_SIGMAS if "fixed" in all_results]
    if "shared" in all_results:
        panels.append(("shared model (all sigma)", EVAL_SIGMAS[0], "shared"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), squeeze=False)
    for ax, (title, s, setup) in zip(axes[0], panels):
        order = np.argsort(all_results[setup][(s, ref, n_band)]["cov_diag_th"])
        for w in args.weights:
            r = all_results[setup][(s, w, n_band)]
            x = np.arange(len(order))
            ax.plot(x, r["cov_diag_th"][order], color=COLORS[w], ls=LINESTYLES[w], lw=1.4,
                    label=f"{LABELS[w]} theory")
            ax.plot(x, r["cov_diag_emp"][order], ".", color=COLORS[w], ms=3, alpha=0.6)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"parameter (sorted by Var under {LABELS[ref]})", fontsize=8)
        ax.grid(alpha=0.3, which="both")
    axes[0, 0].set_ylabel("Var(theta_j)  (dots = empirical)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Per-parameter variance for each weighting, N = {n_band}, {args.reps} replicates "
                 f"(at fixed sigma, none and sigma^4 coincide)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_param_ratio(all_results, args, path, csv_path, baseline="approx"):
    """Per-parameter variance ratio Var_w(theta_j) / Var_baseline(theta_j), theory vs empirical.
    Cov_ideal <= Cov_w for any weighting w (Loewner order), so every ideal ratio is <= 1."""
    n_band = args.n_grid[len(args.n_grid) // 2]
    comps = [w for w in ["approx", "ideal", "ideal_clamped"] if w in args.weights and w != baseline]
    if baseline not in args.weights or not comps:
        return
    panels = []                                   # (title, results key sigma, setup)
    for setup, results in all_results.items():
        sig_list = EVAL_SIGMAS if setup == "fixed" else EVAL_SIGMAS[:1]
        for s in sig_list:
            panels.append((f"fixed sigma = {s:g}" if setup == "fixed" else "shared model (all sigma)",
                           s, setup))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), squeeze=False)
    rows = []
    for ax, (title, s, setup) in zip(axes[0], panels):
        base = all_results[setup][(s, baseline, n_band)]
        for w in comps:
            r = all_results[setup][(s, w, n_band)]
            th = r["cov_diag_th"] / base["cov_diag_th"]
            em = r["cov_diag_emp"] / base["cov_diag_emp"]
            order = np.argsort(th)
            ax.plot(np.arange(len(th)), th[order], color=COLORS[w], lw=1.5,
                    label=f"{LABELS[w]} / {LABELS[baseline]}, theory")
            ax.plot(np.arange(len(th)), em[order], ".", color=COLORS[w], ms=4, alpha=0.7,
                    label=f"{LABELS[w]} / {LABELS[baseline]}, empirical")
            for j in range(len(th)):
                rows.append([setup, "all" if setup == "shared" else s, w, j, th[j], em[j]])
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("parameter (sorted by theory ratio)")
        ax.grid(alpha=0.3, which="both")
    axes[0, 0].set_ylabel(f"Var_w(theta_j) / Var_{baseline}(theta_j)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Per-parameter variance relative to {LABELS[baseline]} (denominator), N = {n_band}, "
                 f"{args.reps} replicates; theory predicts the unclamped ideal ratio <= 1")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["setup", "sigma", "weighting", "param", "ratio_theory", "ratio_emp"])
        for r in rows:
            wr.writerow(r[:4] + [f"{r[4]:.6g}", f"{r[5]:.6g}"])


def plot_gradients(grad, args, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(EVAL_SIGMAS))
    width = 0.8 / len(args.weights)
    for k, w in enumerate(args.weights):
        for ax, i_th, i_em in [(axes[0], 0, 1), (axes[1], 2, 3)]:
            th = [grad[(s, w)][i_th] for s in EVAL_SIGMAS]
            em = [grad[(s, w)][i_em] for s in EVAL_SIGMAS]
            ax.bar(x + (k - (len(args.weights) - 1) / 2) * width, th, width, color=COLORS[w],
                   alpha=0.7, label=LABELS[w])
            ax.plot(x + (k - (len(args.weights) - 1) / 2) * width, em, "k.", ms=4)
    for ax, t in zip(axes, ["raw tr Cov(g)  (depends on weight scale)",
                            "scale-free: E_x Var[psi H^-1 g]  (= N x param variance)"]):
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s:g}" for s in EVAL_SIGMAS])
        ax.set_xlabel("sigma (fixed-sigma models)")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=7)
    fig.suptitle("Per-sample DSM-noise gradient covariance at theta* (bars = theory, dots = empirical)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", default=WEIGHTS, choices=WEIGHTS)
    p.add_argument("--kx", type=int, default=20, help="B-splines along x_t (CDF scale)")
    p.add_argument("--ks", type=int, default=10, help="B-splines along log sigma (shared setup)")
    p.add_argument("--n-grid", type=int, nargs="+", default=[1000, 10000, 100000])
    p.add_argument("--reps", type=int, default=200, help="posterior redraws per design")
    p.add_argument("--rep-chunk", type=int, default=50)
    p.add_argument("--reps-uncond", type=int, default=50, help="resampled datasets per N")
    p.add_argument("--n-ref", type=int, default=200000)
    p.add_argument("--n-grad", type=int, default=20000)
    p.add_argument("--n-eval", type=int, default=2000)
    p.add_argument("--sigma-min", type=float, default=0.0033)
    p.add_argument("--sigma-max", type=float, default=50.0)
    p.add_argument("--clamp", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--setups", nargs="+", default=["fixed", "shared"], choices=["fixed", "shared"])
    p.add_argument("--outdir", type=str,
                   default="/mnt/storage/fast/diffusion_analysis/output/gmm_second_order_variance")
    args = p.parse_args()
    args.n_grid = sorted(args.n_grid)

    torch.set_num_threads(args.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    gmm = GMM1D(dev)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    data_mean = float((gmm.pi * gmm.mu).sum())
    data_var = float((gmm.pi * (gmm.var + gmm.mu ** 2)).sum()) - data_mean ** 2
    log_lo, log_hi = np.log(args.sigma_min), np.log(args.sigma_max)
    t0 = time.time()

    rows, err_rows, all_results = [], [], {}
    for setup in args.setups:
        feats = Splines(gmm, args.kx, args.ks, data_var, log_lo, log_hi, setup == "shared")
        results, uncond, grad = {}, {w: {} for w in args.weights}, {}
        xe = {}
        for s in EVAL_SIGMAS:
            x_eval, grid = eval_sets(gmm, s, args.n_eval, 200, gen)
            xe[s] = {"eval": (x_eval, torch.full_like(x_eval, s)),
                     "grid": (grid, torch.full_like(grid, s))}
        if setup == "shared":
            sigma_fn = lambda n, g: torch.exp(log_lo + (log_hi - log_lo) * torch.rand(
                n, dtype=torch.float64, device=dev, generator=g))
        for n in args.n_grid:
            designs = {}
            if setup == "shared":
                _, xt, sig = sample_design(gmm, n, sigma_fn, gen)
                designs = {s: (xt, sig) for s in EVAL_SIGMAS}
            else:
                for s in EVAL_SIGMAS:
                    _, xt, sig = sample_design(gmm, n, lambda m, g, s=s: torch.full(
                        (m,), s, dtype=torch.float64, device=dev), gen)
                    designs[s] = (xt, sig)
            for w in args.weights:
                if setup == "shared":
                    # one fit, evaluated at every sigma
                    xe_all = {f"{k}_{s}": v for s in EVAL_SIGMAS for k, v in xe[s].items()}
                    out = conditional(gmm, feats, *designs[EVAL_SIGMAS[0]], w, args, xe_all, gen)
                    per_s = {s: {"cov_diag_th": out["cov_diag_th"], "cov_diag_emp": out["cov_diag_emp"],
                                 "mean_shift": out["mean_shift"], "msd_sm": out["msd_sm"],
                                 **{f"var_{t}_{k}": out[f"var_{t}_{k}_{s}"] for t in ["emp", "th"]
                                    for k in ["eval", "grid"]},
                                 **{f"{t}_eval": out[f"{t}_eval_{s}"] for t in ["bias2", "mse"]}}
                              for s in EVAL_SIGMAS}
                else:
                    per_s = {s: conditional(gmm, feats, *designs[s], w, args, xe[s], gen)
                             for s in EVAL_SIGMAS}
                for s in EVAL_SIGMAS:
                    r = per_s[s]
                    _, s2e = gmm.scores(*xe[s]["eval"])
                    denom = (s2e ** 2).mean().item()
                    r["relvar_th"] = r["var_th_eval"].mean() / denom
                    r["relvar_emp"] = r["var_emp_eval"].mean() / denom
                    r["grid"] = xe[s]["grid"][0].cpu().numpy()
                    results[(s, w, n)] = r
                    rows.append([setup, s, w, n, r["relvar_th"], r["relvar_emp"],
                                 r["relvar_emp"] / r["relvar_th"], r["mean_shift"]])
                    err_rows.append([setup, s, w, n, r["msd_sm"], r["bias2_eval"].mean() / denom,
                                     r["mse_eval"].mean() / denom, r["relvar_emp"]])
                    print(f"[{setup:6s}] sigma={s:<7g} {w:14s} N={n:<7d} rel.var theory "
                          f"{r['relvar_th']:.3e} emp {r['relvar_emp']:.3e} "
                          f"(ratio {r['relvar_emp'] / r['relvar_th']:.2f})  "
                          f"unbiased z {r['mean_shift']:.2f}  [{time.time() - t0:.0f}s]",
                          flush=True)
        all_results[setup] = results

        if setup == "fixed":
            for s in EVAL_SIGMAS:
                fn = lambda m, g, s=s: torch.full((m,), s, dtype=torch.float64, device=dev)
                for w in args.weights:
                    grad[(s, w)] = gradient_stats(gmm, feats, fn, w, args, xe[s]["eval"], gen)
                    print(f"[grad  ] sigma={s:<7g} {w:14s} raw tr Cov(g) th {grad[(s, w)][0]:.3e} "
                          f"emp {grad[(s, w)][1]:.3e} | scale-free th {grad[(s, w)][2]:.3e} "
                          f"emp {grad[(s, w)][3]:.3e}", flush=True)
            plot_gradients(grad, args, os.path.join(args.outdir, "gradient_covariance.png"))
            with open(os.path.join(args.outdir, "gradient_covariance.csv"), "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["sigma", "weighting", "raw_trcov_theory", "raw_trcov_emp",
                             "scalefree_theory", "scalefree_emp"])
                for (s, w), v in grad.items():
                    wr.writerow([s, w] + [f"{x:.6g}" for x in v])
            plot_setup(results, args, "Fixed sigma: one linear model per noise level",
                       os.path.join(args.outdir, "variance_fixed_sigma.png"))
        else:
            for w in args.weights:
                u = unconditional(gmm, feats, sigma_fn, w, args, {s: xe[s]["eval"] for s in EVAL_SIGMAS}, gen)
                uncond[w] = u
                for s in EVAL_SIGMAS:
                    print(f"[uncond] sigma={s:<7g} {w:14s} bias^2/s2^2 {u[s]['bias2'] / u[s]['s2_sq']:.3e}  "
                          + "  ".join(f"N={n}: mse th {(u[s]['bias2'] + u[s]['var_unit'] / n) / u[s]['s2_sq']:.3e}"
                                      f" emp {u[s]['mse_emp'][n] / u[s]['s2_sq']:.3e}" for n in args.n_grid),
                          flush=True)
            plot_setup(results, args, "Shared model over log-uniform sigma",
                       os.path.join(args.outdir, "variance_shared_model.png"), uncond)
            with open(os.path.join(args.outdir, "unconditional.csv"), "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["sigma", "weighting", "N", "bias2_rel", "mse_rel_theory", "mse_rel_emp",
                             "var_rel_emp"])
                for w in args.weights:
                    for s in EVAL_SIGMAS:
                        u = uncond[w][s]
                        for n in args.n_grid:
                            wr.writerow([s, w, n, f"{u['bias2'] / u['s2_sq']:.6g}",
                                         f"{(u['bias2'] + u['var_unit'] / n) / u['s2_sq']:.6g}",
                                         f"{u['mse_emp'][n] / u['s2_sq']:.6g}",
                                         f"{u['var_emp'][n] / u['s2_sq']:.6g}"])

    plot_cov_check(all_results, args, os.path.join(args.outdir, "covariance_check.png"))
    plot_param_variance(all_results, args, os.path.join(args.outdir, "param_variance.png"))
    for base in ["approx", "none"]:
        plot_param_ratio(all_results, args, os.path.join(args.outdir, f"param_variance_ratio_vs_{base}.png"),
                         os.path.join(args.outdir, f"param_variance_ratio_vs_{base}.csv"), base)
    with open(os.path.join(args.outdir, "conditional_variance.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["setup", "sigma", "weighting", "N", "relvar_theory", "relvar_emp",
                     "emp_over_theory", "unbiased_z"])
        for r in rows:
            wr.writerow(r[:4] + [f"{x:.6g}" for x in r[4:]])
    with open(os.path.join(args.outdir, "error_vs_sm.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        # msd_sm: E|theta_DSM - theta_SM|^2; bias2/mse/var: score error vs the true s2, relative to E s2^2
        wr.writerow(["setup", "sigma", "weighting", "N", "msd_sm", "bias2_rel", "mse_rel", "var_rel"])
        for r in err_rows:
            wr.writerow(r[:4] + [f"{x:.6g}" for x in r[4:]])
    print(f"done in {time.time() - t0:.0f}s, saved to {args.outdir}/", flush=True)


if __name__ == "__main__":
    main()
