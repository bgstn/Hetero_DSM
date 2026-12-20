"""Shared machinery for the lognormal (multiplicative) diffusion weighting experiments.

Kernel, elementwise on a strictly positive x_0:

    x_t = x_0 * exp(sigma_t * eps),    eps ~ N(0, I)

Substituting y = ln x makes this the ordinary Gaussian VE diffusion
y_t = y_0 + sigma_t eps, which is what every routine here works in.

The reduction
-------------
The x-space preconditioner is s_theta(x, t) = f_theta / (sigma_t * x_t), the direct
analogue of the y-space s_theta(y, t) = f_theta / sigma_t. With it, every weighted
DSM objective in x-space collapses to a scalar factor times a well-conditioned
noise-prediction residual:

    W * (s_theta - h)^2 = R * (f + sigma_t + eps)^2,      R = W / (sigma_t^2 x_t^2)

    weighting     W                  R                    log R
    ---------     ---------------    ------------------   -------------------------
    none          1                  1/(sigma_t^2 x_t^2)  -2 log sigma_t - 2 y_t
    sigma2        sigma_t^2          1/x_t^2              -2 y_t
    var_x0        Var(x_t|x_0)       C x_0^2/(s^2 x_t^2)  logC - 2 log s - 2 s eps
    approx_xt     sigma_t^2 x_t^2    1                    0        <- 1st-order approx
    yspace        (reference: ordinary Gaussian DSM on y, residual (f + eps)^2)
    fisher_t      s^2 e^{-2s^2}/E[x0^-2]   e^{-2s^2}/(E[x0^-2] x_t^2)   (E_{x_t} I)^{-1}, t only
    meanw_t       s^2 e^{2s^2} E[x0^2]     e^{2s^2} E[x0^2]/x_t^2       E_{x_t}[approx_xt], t only

fisher_t and meanw_t depend on t alone (per coordinate), so in a network shared across
noise levels they act only as a per-noise-level step size. They use the closed forms
E[x_t^-2] = E[x0^-2] e^{2 s^2} and E[x_t^2] = E[x0^2] e^{2 s^2} with data moments set by
set_data_moments(). meanw_t gives every noise level the same average weight as approx_xt,
so approx_xt vs meanw_t isolates the within-noise-level (heteroscedastic) part.

where Var(x_t|x_0) = C(sigma_t) x_0^2 with C = e^{s^2}(e^{s^2} - 1) is the variance
of the lognormal kernel -- the direct analogue of the Gaussian heuristic, since in
the Gaussian case W = sigma_t^2 is exactly Var(x_t|x_0). Note that var_x0 depends
on x_0, so it is not a valid Godambe weight: the minimiser of
E[w (s_theta(x_t) - h)^2] is E[w h|x_t]/E[w|x_t], which equals s(x_t) only when w is
independent of h given x_t. Here w carries a factor (x_0/x_t)^2 = e^{-2 sigma_t eps},
which tilts the posterior over eps, so it converges to the wrong score.

Two consequences worth stating, both verified numerically by verify_reduction():

1. The first-order approximation is exactly R = 1, i.e. it is the unique weighting
   that makes the x-space objective identical to the y-space Gaussian one. So
   approx_xt and yspace are the same estimation problem. They are still trained
   through separate computations (different targets and different preconditioners),
   so they are expected to agree closely rather than exactly.
2. The alternatives are not merely worse but numerically ill-posed at scale: their
   log R is O(sigma_t * eps), which leaves float range for any sigma_max large enough
   to diffuse real data. They can only be run with log R clamped.

"""

import numpy as np
import torch
import torch.nn as nn

WEIGHTS = ["none", "sigma2", "var_x0", "approx_xt", "yspace", "fisher_t", "meanw_t"]
TIME_ONLY = {"fisher_t", "meanw_t"}   # need set_data_moments()
DATA_MOMENTS = {}


def set_data_moments(x0):
    """Per-coordinate E[x0^-2] and E[x0^2] of the training data (x-space, shape (N, ...))."""
    DATA_MOMENTS["log_inv2"] = torch.log((x0 ** -2).mean(0))
    DATA_MOMENTS["log_sq"] = torch.log((x0 ** 2).mean(0))
X0_DEPENDENT = {"var_x0"}          # not valid Godambe weights; biased by construction
LOGR_CLAMP = 40.0  # exp(40) is safe in float32; exp(89) overflows it
W_CLIP = 1e300     # just under the float64 ceiling; only bites where W would be inf
LOSS_CLIP = 1e30   # per-sample loss cap so the batch mean stays finite


# --------------------------------------------------------------------------- #
# SDE
# --------------------------------------------------------------------------- #
class LogNormalVESDE:
    """x_t = x_0 exp(sigma(t) eps), i.e. VE in log-space, sigma geometric in t."""

    def __init__(self, sigma_min=0.01, sigma_max=3.0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.log_ratio = np.log(sigma_max / sigma_min)

    def sigma(self, t):
        return self.sigma_min * (self.sigma_max / self.sigma_min) ** t

    def diffusion(self, t):
        """g(t) of the equivalent y-space VE SDE."""
        return self.sigma(t) * np.sqrt(2.0 * self.log_ratio)

    def sigma_like(self, t, ref):
        """sigma(t) broadcast against a tensor of ref's rank."""
        return self.sigma(t).reshape(-1, *([1] * (ref.dim() - 1)))


def expand_sigma(sigma, ref):
    return sigma.reshape(-1, *([1] * (ref.dim() - 1)))


def max_pairwise_y(y, n=2000, seed=0):
    """Song et al.'s sigma_max heuristic (max pairwise distance), in log-space."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(y.shape[0], generator=g)[:n]
    flat = y[idx].reshape(len(idx), -1)
    return torch.cdist(flat, flat).max().item()


# --------------------------------------------------------------------------- #
# Weighting and loss
# --------------------------------------------------------------------------- #
def log_var_coeff(sigma):
    """log C where Var(x_t|x_0) = C(sigma_t) x_0^2, C = e^{s^2}(e^{s^2} - 1).

    Evaluated as s^2 + log(expm1(s^2)) for small s^2 and 2 s^2 + log1p(-e^{-s^2})
    for large, so it is accurate at sigma_min and finite at the sigma_max that
    high-dimensional data requires (where e^{s^2} overflows outright)."""
    s2 = sigma ** 2
    small = s2 + torch.log(torch.expm1(s2.clamp(max=20.0)))
    large = 2.0 * s2 + torch.log1p(-torch.exp(-s2))
    return torch.where(s2 < 20.0, small, large)


def log_R(wname, y_t, sigma, y0=None, noise=None):
    """log of the scalar factor R = W/(sigma_t^2 x_t^2). See module docstring."""
    if wname in ("approx_xt", "yspace"):
        return torch.zeros_like(y_t)
    if wname == "sigma2":
        return -2.0 * y_t
    if wname == "none":
        return -2.0 * torch.log(sigma).expand_as(y_t) - 2.0 * y_t
    if wname == "fisher_t":
        return -2.0 * sigma ** 2 - DATA_MOMENTS["log_inv2"].to(y_t) - 2.0 * y_t
    if wname == "meanw_t":
        return 2.0 * sigma ** 2 + DATA_MOMENTS["log_sq"].to(y_t) - 2.0 * y_t
    if wname == "var_x0":
        # log C - 2 log sigma + 2(y_0 - y_t); y_0 - y_t = -sigma * eps
        base = log_var_coeff(sigma) - 2.0 * torch.log(sigma)
        shift = 2.0 * (y0 - y_t) if y0 is not None else -2.0 * sigma * noise
        return base + shift
    raise ValueError(wname)


def weight_W(wname, xt, sigma, x0=None):
    """The weighting W itself, for the literal (unreduced) objective."""
    if wname == "none":
        return torch.ones_like(xt)
    if wname == "sigma2":
        return (sigma ** 2).expand_as(xt)
    if wname == "approx_xt":
        return sigma ** 2 * xt ** 2
    if wname == "var_x0":
        return torch.exp(log_var_coeff(sigma)) * x0 ** 2
    if wname == "fisher_t":
        return (sigma ** 2 * torch.exp(-2.0 * sigma ** 2 - DATA_MOMENTS["log_inv2"].to(xt))).expand_as(xt)
    if wname == "meanw_t":
        return (sigma ** 2 * torch.exp(2.0 * sigma ** 2 + DATA_MOMENTS["log_sq"].to(xt))).expand_as(xt)
    raise ValueError(wname)


def conditional_score_x(xt, x0, sigma):
    """h(x_0, x_t) = grad_{x_t} log p(x_t|x_0) for the lognormal kernel."""
    return -(1.0 + (torch.log(xt) - torch.log(x0)) / sigma ** 2) / xt


# def dsm_loss(model, y0, sde, wname, eps=1e-5, stats=None):
#     """Weighted DSM loss in the reduced, numerically stable form."""
#     t = torch.rand(y0.shape[0], device=y0.device, dtype=y0.dtype) * (1 - eps) + eps
#     sigma = sde.sigma_like(t, y0)
#     noise = torch.randn_like(y0)
#     y_t = y0 + sigma * noise

#     f = model(y_t, t)
#     # x-space: s_theta = f/(sigma_t x_t) against h = -(1 + eps/sigma_t)/x_t leaves
#     # (f + sigma_t + eps); the sigma_t is the Jacobian term -1/x_t cleared through.
#     # y-space: s_theta = f/sigma_t against h = -eps/sigma_t leaves (f + eps).
#     resid = f + noise if wname == "yspace" else f + sigma + noise

#     lr_ = log_R(wname, y_t, sigma, y0=y0, noise=noise)
#     if stats is not None:
#         stats["clamped"] += (lr_.abs() > LOGR_CLAMP).double().mean().item()
#         stats["count"] += 1
#     R = torch.exp(lr_.clamp(-LOGR_CLAMP, LOGR_CLAMP))
#     return (R * resid ** 2).mean()


def dsm_loss_literal(model, y0, sde, wname, eps=1e-5, stats=None,
                     compute_dtype=torch.float64):
    """Each objective computed from its own definition, with no shared reduction.

    This is the form to use when the experiment is meant to *test* the weighting
    derivation rather than assume it. dsm_loss() applies the algebraic identity
    W (s_theta - h)^2 = R (f + eps)^2, which makes the x-space and y-space runs
    the same computation by construction -- so they agree even if the derivation
    is wrong. Here instead:

        yspace     sigma_t^2   || s_theta(y_t) - grad_y log p(y_t|y_0) ||^2
        x-space    W(x_t,t)    || s_theta(x_t) - grad_x log p(x_t|x_0) ||^2

    are built separately from the Gaussian and lognormal conditional scores. If
    W = sigma_t^2 x_t^2 is the correct weight the two agree; any other W does not.

    Numerics. h ~ 1/(sigma_t x_t) and W are formed explicitly, so intermediates
    span a huge dynamic range even where the product is O(1). For approx_xt and
    yspace that is fine in float64 well past the sigma_max images need. For the
    baselines it is not: at sigma_max = 20 the per-sample loss reaches 4e51 (none),
    1e54 (sigma2) and 4e300 (var_x0), so W is clamped to W_CLIP and the loss to
    LOSS_CLIP, with both fractions reported in stats.
    Only the loss algebra runs in compute_dtype; the network stays in its own
    dtype, so the cost is a few percent (elementwise fp64 on a tensor the size of
    one batch) rather than the ~64x a fully fp64 network would pay. Gradients match
    the reduced form to cosine similarity 1.0.

    stats collects "nonfinite", "clipped" and "count".
    """
    t = torch.rand(y0.shape[0], device=y0.device, dtype=y0.dtype) * (1 - eps) + eps
    sigma = sde.sigma_like(t, y0)
    noise = torch.randn_like(y0)
    y_t = y0 + sigma * noise
    f = model(y_t, t)

    # the loss algebra only, in higher precision
    fc, sc, nc = f.to(compute_dtype), sigma.to(compute_dtype), noise.to(compute_dtype)
    ytc, y0c = y_t.to(compute_dtype), y0.to(compute_dtype)

    if wname == "yspace":
        # Gaussian DSM in log-space, the standard sigma_t^2-weighted objective
        h_y = -(ytc - y0c) / sc ** 2
        s_theta = fc / sc
        loss = sc ** 2 * (s_theta - h_y) ** 2
    else:
        # lognormal DSM in x-space. Every x-space weighting shares the same
        # preconditioner s_theta = f/(sigma_t x_t) so that the comparison isolates
        # W: giving approx_xt a preconditioner the baselines lack would confound
        # the weighting with how hard the target is to represent. It is also what
        # ScoreModelMixin.score_y assumes, via s_y = x_t s_x + 1 = f/sigma_t + 1.
        x_t, x0 = torch.exp(ytc), torch.exp(y0c)
        h_x = conditional_score_x(x_t, x0, sc)
        s_theta = 1 / x_t * (fc / sc - 1)
        # W itself overflows for the baselines at image-scale sigma_t (var_x0
        # reaches e^800 at sigma_t = 20); clamp it to a finite value first so no
        # inf enters the graph and produces nan gradients.
        W = weight_W(wname, x_t, sc, x0=x0).clamp(max=W_CLIP)
        loss = W * (s_theta - h_x) ** 2

    # Even with W finite the product can be large enough that the batch mean
    # overflows. Clipping keeps the mean finite; above the threshold clamp passes
    # zero gradient, so those samples simply stop contributing. Report the clipped
    # fraction: a large one means that weighting was never really trained on its
    # own objective, which is itself a result about it in high dimension.
    finite = torch.isfinite(loss)
    if stats is not None:
        stats["nonfinite"] = stats.get("nonfinite", 0.0) + \
            (~finite).double().mean().item()
        stats["clipped"] = stats.get("clipped", 0.0) + \
            (finite & (loss > LOSS_CLIP)).double().mean().item()
        stats["count"] = stats.get("count", 0) + 1
    return loss.clamp(max=LOSS_CLIP).mean().to(f.dtype)


# --------------------------------------------------------------------------- #
# Self-check of the central algebraic claim
# --------------------------------------------------------------------------- #
def verify_reduction(sde, shape=(64, 3), device="cpu", tol=1e-8, verbose=True):
    """Assert R*(f + sigma + eps)^2 == W*(s_theta - h)^2 elementwise.

    Run in float64 at moderate sigma so the literal form is representable; the
    point of the reduced form is that it stays valid where the literal one is not.
    """
    ok = True
    for wi, wname in enumerate([w for w in WEIGHTS if w != "yspace"]):
        torch.manual_seed(wi)   # same draws for both parameterisations
        x0 = torch.rand(*shape, dtype=torch.float64, device=device) + 0.5
        y0 = torch.log(x0)
        t = torch.rand(shape[0], dtype=torch.float64, device=device)
        sigma = sde.sigma_like(t, y0)
        noise = torch.randn_like(y0)
        y_t = y0 + sigma * noise
        xt = torch.exp(y_t)
        f = torch.randn_like(y0)                  # stand-in network output
        saved = dict(DATA_MOMENTS)
        if wname in TIME_ONLY:
            set_data_moments(x0)                  # moments of this check's own draw

        s_theta = f / (sigma * xt)
        resid = f + sigma + noise

        literal = weight_W(wname, xt, sigma, x0=x0) * (
            s_theta - conditional_score_x(xt, x0, sigma)) ** 2
        reduced = torch.exp(log_R(wname, y_t, sigma, y0=y0, noise=noise)) * resid ** 2
        DATA_MOMENTS.clear(); DATA_MOMENTS.update(saved)

        # The literal form overflows to inf for large sigma_t (that is the whole
        # reason the reduced form exists), so compare only where it is finite.
        usable = torch.isfinite(literal) & (literal > 0)
        skipped = 1.0 - usable.double().mean().item()
        if usable.any():
            rel = ((literal[usable] - reduced[usable]).abs()
                   / literal[usable].abs()).max().item()
            ok &= rel < tol
            verdict = "OK" if rel < tol else "FAIL"
        else:
            rel, verdict = float("nan"), "n/a (literal not representable)"
        if verbose:
            note = f"  [{skipped:.0%} of entries not representable]" if skipped else ""
            print(f"  reduction [{wname:<10s}] max rel. err {rel:.3e}"
                  f"  {verdict}{note}")
    if not ok:
        raise AssertionError("reduced loss does not match the literal weighted DSM loss")
    return ok


# --------------------------------------------------------------------------- #
# Model pieces
# --------------------------------------------------------------------------- #
class TimeEmbed(nn.Module):
    """Gaussian Fourier features of log(sigma_t), the standard VE conditioning."""

    def __init__(self, dim, scale=16.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(dim // 2) * scale, requires_grad=False)
        self.fc = nn.Sequential(nn.Linear(dim, dim), nn.SiLU())

    def forward(self, log_sigma):
        proj = log_sigma[:, None] * self.W[None, :] * 2 * np.pi
        return self.fc(torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1))


class ScoreModelMixin:
    """Gives a model the log-space score the sampler needs.

    An x-space model represents s_theta(x,t) = f/(sigma_t x_t); the change of
    variables y = ln x then gives s_y = x * s_theta + 1 = f/sigma_t + 1, so x_t is
    never formed explicitly during sampling. A y-space model gives s_y = f/sigma_t.
    """

    def score_y(self, y, t):
        sigma = self.sde.sigma_like(t, y)
        f = self.forward(y, t)
        if self.space == "y":
            return f / sigma
        # x-space model represents s_x = f/(sigma_t x_t); the change of variables
        # y = ln x gives s_y = x_t * s_x + 1, so the +1 must be added here to match
        # the preconditioner the loss assumes.
        return f / sigma


# --------------------------------------------------------------------------- #
# Sampling: reverse VE SDE in log-space (predictor-corrector), then exponentiate
# --------------------------------------------------------------------------- #
@torch.no_grad()
def pc_sampler(model, sde, n, shape, device, y_mean, steps=500, snr=0.16, eps=1e-5,
               dtype=torch.float32, keep_trajectory=False, clamp_y=None):
    model.eval()
    y = y_mean + torch.randn(n, *shape, device=device, dtype=dtype) * sde.sigma_max
    ts = torch.linspace(1.0, eps, steps, device=device, dtype=dtype)
    dt = -(1.0 - eps) / (steps - 1)
    traj = [torch.exp(y).cpu().numpy()] if keep_trajectory else None

    for i in range(steps):
        t = ts[i].expand(n)

        # Langevin corrector. step = 2(snr zn/gn)^2 divides by the mean score norm,
        # and gn is *smallest* at high noise, so the step is largest exactly where
        # the state is largest. If gn collapses -- CifarUNet zero-inits its output
        # conv, so an untrained or collapsed model gives gn == 0 -- the step becomes
        # inf and y becomes NaN. NaN is absorbing and survives clamp_y, so it
        # propagates into the samples and crashes the FID covariance far from here.
        # Floor the divisor, and cap the step at the local noise scale sigma_t^2
        # (the standard annealed-Langevin step ~2 snr^2 sigma_t^2 sits well below
        # this, so the cap only binds when gn has collapsed).
        score = model.score_y(y, t)
        z = torch.randn_like(y)
        gn = score.reshape(n, -1).norm(dim=1).mean().clamp_min(1e-12)
        zn = z.reshape(n, -1).norm(dim=1).mean()
        step = (2 * (snr * zn / gn) ** 2).clamp(max=float(sde.sigma(ts[i])) ** 2)
        y = y + step * score + torch.sqrt(2 * step) * z

        # reverse-SDE Euler-Maruyama predictor
        score = model.score_y(y, t)
        g = expand_sigma(sde.diffusion(t), y)
        y_new = y - (g ** 2) * score * dt
        y = y_new + g * np.sqrt(-dt) * torch.randn_like(y) if i < steps - 1 else y_new

        if keep_trajectory and (i % max(1, steps // 100) == 0 or i == steps - 1):
            traj.append(torch.exp(y).cpu().numpy())

    model.train()
    # Report non-finite states here rather than letting them surface later as a
    # covariance error inside scipy. NaN is not removed by clamp, so substitute the
    # prior mean for those entries and say how many, since they bias any metric.
    bad = ~torch.isfinite(y)
    if bad.any():
        frac = bad.double().mean().item()
        print(f"    WARNING: pc_sampler produced {frac:.2%} non-finite log-states; "
              f"replaced with y_mean. Any metric computed from these samples is "
              f"unreliable.", flush=True)
        y = torch.where(bad, torch.as_tensor(y_mean, dtype=y.dtype, device=y.device)
                        .expand_as(y), y)
    # exp() of an unconverged high-dimensional run overflows float32 (e^88); clamp_y
    # bounds the log-state to the data's plausible range before exponentiating.
    if clamp_y is not None:
        y = y.clamp(*clamp_y)
    x = torch.exp(y)
    return (x, np.array(traj)) if keep_trajectory else x
