"""Lognormal (multiplicative) diffusion on CIFAR-10: the DSM weighting test at scale.

Kernel, R-factor reduction, sampler and the absorbed-Jacobian preconditioner all
live in lognormal_common.py. CIFAR pixels are shifted into (0, 1] before taking
logs so that ln x is defined:

    x_0 = shift + (1 - shift) * pixel        (shift = 0.1)

Scale warning
-------------
sigma_max follows the max-pairwise-distance heuristic in log-space, which over 3072
dimensions lands around 60-90. For the weightings other than approx_xt/yspace,
log R = O(sigma_t * eps) then runs to several hundred, far outside float range, so
they are trained with log R clamped and the clamped fraction is reported. Expect
them to be not merely worse but degenerate at this scale -- that is a result about
those weightings in high dimension, not a tuning failure. The informative
comparisons here are approx_xt vs yspace (does the equivalence hold at scale?) and
var_x0 vs approx_xt (does x_0-dependence bias the estimator?).

Data
----
Expects CIFAR-10 python batches under ./data. If missing:
    curl -sSL -o data/cifar-10-python.tar.gz \\
        https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz
    tar xzf data/cifar-10-python.tar.gz -C data

Usage
-----
    python lognormal_cifar.py --smoke                       # tiny, fits ~4GB
    python lognormal_cifar.py --weights approx_xt yspace    # one pair per GPU
    python lognormal_cifar.py --iters 400000 --batch-size-grid 128 --lr-grid 2e-4 --amp
    python lognormal_cifar.py --batch-size-grid 64 128 256 --lr-grid 2e-3 2e-4 2e-5
"""

import argparse
import os
import pickle
import tarfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import trange

from lognormal_common import (WEIGHTS, LogNormalVESDE, ScoreModelMixin, TimeEmbed,
                              dsm_loss_literal, max_pairwise_y,
                              pc_sampler, verify_reduction)

DATA_DIR = os.environ.get("CIFAR_DATA_DIR",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
CIFAR_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"


# --------------------------------------------------------------------------- #
# torch version compatibility (developed on 1.9, intended to run on 2.x)
# --------------------------------------------------------------------------- #
def amp_autocast(enabled):
    """torch.amp.autocast on 2.4+, torch.cuda.amp.autocast before it."""
    try:
        return torch.amp.autocast("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=enabled)


def amp_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def torch_load(path, map_location):
    """torch>=2.6 defaults weights_only=True, which rejects the args dict."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def save_atomic(obj, path):
    """Write then rename, so a pod killed mid-save never leaves a truncated ckpt."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _ensure_cifar():
    root = os.path.join(DATA_DIR, "cifar-10-batches-py")
    if os.path.isdir(root):
        return root
    tar = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
    if os.path.isfile(tar):
        with tarfile.open(tar) as t:
            t.extractall(DATA_DIR)
        return root
    raise SystemExit(
        f"CIFAR-10 not found under {DATA_DIR}.\n"
        f"  mkdir -p {DATA_DIR}\n"
        f"  curl -sSL -o {tar} {CIFAR_URL}\n"
        f"  tar xzf {tar} -C {DATA_DIR}")


def load_cifar(shift=0.1):
    """Returns (train_x0, train_y, test_x0, test_y); x0 strictly positive."""
    root = _ensure_cifar()

    def read(names):
        xs, ys = [], []
        for n in names:
            with open(os.path.join(root, n), "rb") as f:
                d = pickle.load(f, encoding="bytes")
            xs.append(d[b"data"])
            ys.append(np.array(d[b"labels"]))
        x = np.concatenate(xs).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        return torch.from_numpy(x), torch.from_numpy(np.concatenate(ys)).long()

    tr_x, tr_y = read([f"data_batch_{i}" for i in range(1, 6)])
    te_x, te_y = read(["test_batch"])
    return (shift + (1 - shift) * tr_x, tr_y, shift + (1 - shift) * te_x, te_y)


def to_image(x, shift=0.1):
    return ((x - shift) / (1.0 - shift)).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
# UNet
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    def __init__(self, cin, cout, edim, dropout=0.1):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, cin), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.film = nn.Linear(edim, cout)
        self.n2 = nn.GroupNorm(min(32, cout), cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.film(e)[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(min(32, ch), ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        self.ch = ch

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        att = torch.softmax(q.transpose(1, 2) @ k / np.sqrt(c), dim=-1)
        out = (v @ att.transpose(1, 2)).reshape(b, c, h, w)
        return x + self.proj(out)


class CifarUNet(nn.Module, ScoreModelMixin):
    """Predicts f from the log-space state y_t. See ScoreModelMixin for s_y."""

    def __init__(self, sde, space="x", ch=128, ch_mult=(1, 2, 2, 2), num_res=2,
                 attn_res=(16,), dropout=0.1, edim=None, y_mean=0.0, y_std=1.0):
        super().__init__()
        self.sde, self.space = sde, space
        edim = edim or 4 * ch
        self.register_buffer("y_mean", torch.as_tensor(y_mean))
        self.register_buffer("y_std", torch.as_tensor(y_std))
        self.embed = TimeEmbed(edim)
        self.inp = nn.Conv2d(3, ch, 3, padding=1)

        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        chans, cur, res = [ch], ch, 32
        for i, m in enumerate(ch_mult):
            for _ in range(num_res):
                blk = nn.ModuleList([ResBlock(cur, ch * m, edim, dropout),
                                     AttnBlock(ch * m) if res in attn_res else None])
                self.down.append(blk)
                cur = ch * m
                chans.append(cur)
            if i != len(ch_mult) - 1:
                self.downsample.append(nn.Conv2d(cur, cur, 3, stride=2, padding=1))
                chans.append(cur)
                res //= 2

        self.mid1 = ResBlock(cur, cur, edim, dropout)
        self.mid_attn = AttnBlock(cur)
        self.mid2 = ResBlock(cur, cur, edim, dropout)

        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res + 1):
                blk = nn.ModuleList([ResBlock(cur + chans.pop(), ch * m, edim, dropout),
                                     AttnBlock(ch * m) if res in attn_res else None])
                self.up.append(blk)
                cur = ch * m
            if i != 0:
                self.upsample.append(nn.Conv2d(cur, cur, 3, padding=1))
                res *= 2

        self.outn = nn.GroupNorm(min(32, cur), cur)
        self.outc = nn.Conv2d(cur, 3, 3, padding=1)
        nn.init.zeros_(self.outc.weight)
        nn.init.zeros_(self.outc.bias)
        self.num_res, self.ch_mult = num_res, ch_mult

    def forward(self, y, t):
        e = self.embed(torch.log(self.sde.sigma(t)))
        h = self.inp((y - self.y_mean) / self.y_std)
        hs, di, si = [h], 0, 0
        for i in range(len(self.ch_mult)):
            for _ in range(self.num_res):
                block, attn = self.down[di]; di += 1
                h = block(h, e)
                if attn is not None:
                    h = attn(h)
                hs.append(h)
            if i != len(self.ch_mult) - 1:
                h = self.downsample[si](h)
                si += 1
                hs.append(h)

        h = self.mid2(self.mid_attn(self.mid1(hs[-1], e)), e)

        ui, pi = 0, 0
        for i in reversed(range(len(self.ch_mult))):
            for _ in range(self.num_res + 1):
                block, attn = self.up[ui]; ui += 1
                h = block(torch.cat([h, hs.pop()], dim=1), e)
                if attn is not None:
                    h = attn(h)
            if i != 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
                h = self.upsample[pi](h); pi += 1
        return self.outc(F.silu(self.outn(h)))


# --------------------------------------------------------------------------- #
# EMA
# --------------------------------------------------------------------------- #
class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(),
                                                     alpha=1 - self.decay)

    def copy_to(self, model):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v)


# --------------------------------------------------------------------------- #
# Evaluation
#
# FID uses the standard TF-ported InceptionV3 (pool3, 2048-d) via pytorch-fid, so
# the numbers are comparable with published CIFAR-10 FID. Caveat: the 2048x2048
# covariance is estimated from n_samples points and FID is biased upward at small
# n -- published numbers use 50k. The real-vs-real floor is reported as a gauge.
#
# A small in-script classifier is kept only for class entropy (mode coverage),
# which Inception's 1000-way ImageNet head cannot provide for CIFAR classes.
# --------------------------------------------------------------------------- #
try:
    from pytorch_fid.inception import InceptionV3
    from pytorch_fid.fid_score import calculate_frechet_distance
    HAVE_INCEPTION = True
except ImportError:                                          # pragma: no cover
    HAVE_INCEPTION = False


def load_inception(device):
    if not HAVE_INCEPTION:
        raise SystemExit(
            "pytorch-fid is not installed. Either\n"
            "  pip install --no-deps torchvision==0.10.1 pytorch-fid\n"
            "or pass --fid classifier to use the in-script classifier features "
            "(not comparable with published FID).")
    block = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    return InceptionV3([block]).to(device).eval()


@torch.no_grad()
def inception_stats(net, imgs, device, bs=50):
    """imgs in [0,1], any spatial size; pytorch-fid resizes to 299 internally."""
    feats = []
    for i in trange(0, len(imgs), bs, desc="  inception", leave=False):
        f = net(imgs[i:i + bs].to(device))[0].squeeze(-1).squeeze(-1)
        feats.append(f.double().cpu())
    f = torch.cat(feats).numpy()
    return f.mean(0), np.cov(f, rowvar=False)


class Classifier(nn.Module):
    """Only used for class entropy / mode coverage, not for FID."""

    def __init__(self):
        super().__init__()
        def blk(a, b):
            return [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                    nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                    nn.MaxPool2d(2)]
        self.body = nn.Sequential(*blk(3, 64), *blk(64, 128), *blk(128, 256))
        self.feat = nn.Sequential(nn.Flatten(), nn.Linear(256 * 16, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x, features=False):
        h = self.feat(self.body(x))
        return h if features else self.head(h)


def train_classifier(tr_x, tr_y, te_x, te_y, device, iters=6000, bs=256):
    clf = Classifier().to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    tr_img, te_img = to_image(tr_x), to_image(te_x)
    for _ in trange(iters, desc="  classifier", leave=False):
        idx = torch.randint(0, len(tr_img), (bs,))
        x, y = tr_img[idx].to(device), tr_y[idx].to(device)
        if torch.rand(1).item() < 0.5:
            x = x.flip(-1)
        loss = F.cross_entropy(clf(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    clf.eval()
    n = min(5000, len(te_img))
    with torch.no_grad():
        correct = sum((clf(te_img[i:i + 500].to(device)).argmax(1)
                       == te_y[i:i + 500].to(device)).sum().item()
                      for i in range(0, n, 500))
    return clf, correct / n


@torch.no_grad()
def class_entropy(clf, x, device, bs=250):
    if clf is None:
        return float("nan")
    preds = torch.cat([clf(x[i:i + bs].to(device)).argmax(1).cpu()
                       for i in range(0, len(x), bs)])
    p = torch.bincount(preds, minlength=10).double()
    p = p / p.sum()
    return float(-(p[p > 0] * p[p > 0].log()).sum())


@torch.no_grad()
def classifier_stats(clf, imgs, device, bs=250):
    f = torch.cat([clf(imgs[i:i + bs].to(device), features=True).double().cpu()
                   for i in range(0, len(imgs), bs)]).numpy()
    return f.mean(0), np.cov(f, rowvar=False)


def grid(imgs, path, title, k=64):
    n = int(np.sqrt(k))
    fig, axes = plt.subplots(n, n, figsize=(n, n))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i].permute(1, 2, 0).cpu().numpy().clip(0, 1))
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
@torch.no_grad()
def sample_in_chunks(model, sde, n, device, y_mean, steps, chunk, shift):
    outs = []
    for i in range(0, n, chunk):
        m = min(chunk, n - i)
        x = pc_sampler(model, sde, m, (3, 32, 32), device, y_mean, steps=steps,
                       clamp_y=(np.log(shift) - 6.0, 6.0))
        outs.append(to_image(x, shift).cpu())
    return torch.cat(outs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", default=WEIGHTS, choices=WEIGHTS)
    p.add_argument("--shift", type=float, default=0.1)
    p.add_argument("--iters", type=int, default=200000)
    p.add_argument("--batch-size-grid", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--lr-grid", type=float, nargs="+", default=[2e-3, 2e-4, 2e-5])
    p.add_argument("--ch", type=int, default=128)
    p.add_argument("--num-res", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--amp", action="store_true", help="mixed precision for the UNet")
    p.add_argument("--sigma-min", type=float, default=0.01)
    p.add_argument("--sigma-max", type=float, default=None)
    p.add_argument("--n-samples", type=int, default=10000)
    p.add_argument("--sample-steps", type=int, default=1000)
    p.add_argument("--sample-chunk", type=int, default=250)
    p.add_argument("--clf-iters", type=int, default=6000)
    p.add_argument("--fid", choices=["inception", "classifier"], default="inception",
                   help="inception = standard TF-ported InceptionV3 (published-"
                        "comparable); classifier = in-script CIFAR CNN features")
    p.add_argument("--fid-batch", type=int, default=50)
    p.add_argument("--no-classifier", action="store_true",
                   help="skip the entropy classifier (FID only)")
    p.add_argument("--ckpt-every", type=int, default=20000)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--smoke", action="store_true",
                   help="tiny config for a ~4GB GPU: verifies the pipeline end to end")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=str, default="outputs_cifar")
    args = p.parse_args()

    if args.smoke:
        args.iters, args.ch, args.num_res = 300, 32, 1
        args.batch_size_grid, args.lr_grid = [16], [2e-4]
        args.n_samples, args.sample_steps, args.sample_chunk = 500, 50, 100
        args.clf_iters, args.ema = 200, 0.99

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    tr_x, tr_y, te_x, te_y = load_cifar(args.shift)
    y_train = torch.log(tr_x)
    sigma_max = args.sigma_max or max_pairwise_y(y_train, n=1000)
    sde = LogNormalVESDE(args.sigma_min, sigma_max)
    print(f"data {tuple(tr_x.shape)}  x0 in [{tr_x.min():.3f}, {tr_x.max():.3f}]  "
          f"y0 in [{y_train.min():.2f}, {y_train.max():.2f}]", flush=True)
    print(f"sigma_max (max pairwise dist in log-space) = {sigma_max:.2f}", flush=True)
    verify_reduction(sde)

    y_mean, y_std = y_train.mean().item(), y_train.std().item()
    y_train = y_train.to(device)

    clf, acc = None, float("nan")
    if not args.no_classifier:
        print("\ntraining entropy classifier (mode coverage only, not FID) ...",
              flush=True)
        clf, acc = train_classifier(tr_x, tr_y, te_x, te_y, device,
                                    iters=args.clf_iters)
        print(f"  test accuracy {acc:.4f}", flush=True)

    real = to_image(te_x[:args.n_samples], args.shift)
    real2 = to_image(tr_x[:args.n_samples], args.shift)
    if args.fid == "inception":
        incep = load_inception(device)
        stats_fn = lambda im: inception_stats(incep, im, device, args.fid_batch)
        fid_name, fid_dim = "FID (InceptionV3)", 2048
    else:
        if clf is None:
            raise SystemExit("--fid classifier requires the classifier; drop "
                             "--no-classifier")
        stats_fn = lambda im: classifier_stats(clf, im, device)
        fid_name, fid_dim = "FD (in-script CNN)", 128

    print(f"\ncomputing {fid_name} reference statistics "
          f"(n={args.n_samples}) ...", flush=True)
    mu_r, sig_r = stats_fn(real)
    mu_r2, sig_r2 = stats_fn(real2)
    fd_floor = calculate_frechet_distance(mu_r2, sig_r2, mu_r, sig_r)
    print(f"  real-vs-real floor = {fd_floor:.3f}", flush=True)
    if args.n_samples < 5 * fid_dim:
        print(f"  WARNING: a {fid_dim}x{fid_dim} covariance from {args.n_samples} "
              f"samples is severely\n           under-determined; this score is "
              f"dominated by estimator bias.\n           Published FID uses 50k. "
              f"Raise --n-samples before trusting any ranking.", flush=True)
    grid(real, os.path.join(args.outdir, "real.png"), "real CIFAR-10")

    # Each weighting gets its own (batch size, learning rate) sweep and keeps its best
    # run (lowest Frechet), so no weighting is penalised for shared settings.
    results, grid_rows = {}, []
    for wname in args.weights:
        print(f"\n=== weighting: {wname} ===", flush=True)
        for bs in args.batch_size_grid:
            for lr in args.lr_grid:
                tag = f"{wname}_bs{bs}_lr{lr:.0e}"
                print(f"  --- bs {bs}  lr {lr:.0e} ---", flush=True)
                torch.manual_seed(args.seed)
                model = CifarUNet(sde, space="y" if wname == "yspace" else "x",
                                  ch=args.ch, num_res=args.num_res,
                                  dropout=args.dropout,
                                  y_mean=y_mean, y_std=y_std).to(device)
                nparam = sum(q.numel() for q in model.parameters())
                opt = torch.optim.Adam(model.parameters(), lr=lr)
                ema = EMA(model, args.ema)
                scaler = amp_grad_scaler(args.amp)
                start, stats, hist = 0, {"clamped": 0.0, "count": 0}, []

                ck = os.path.join(args.outdir, f"ckpt_{tag}.pt")
                if args.resume and os.path.isfile(args.resume):
                    st = torch_load(args.resume, map_location=device)
                    model.load_state_dict(st["model"])
                    if "opt" in st:  # the final checkpoint stores no optimizer
                        opt.load_state_dict(st["opt"])
                    ema.shadow = {k: v.to(device) for k, v in st["ema"].items()}
                    start = st["it"]
                    print(f"  resumed from {args.resume} at iter {start}", flush=True)
                print(f"  params {nparam/1e6:.2f}M", flush=True)

                t0 = time.time()
                for it in trange(start, args.iters, desc=f"  {tag}", leave=False):
                    idx = torch.randint(0, y_train.shape[0], (bs,), device=device)
                    y0 = y_train[idx]
                    if torch.rand(1).item() < 0.5:
                        y0 = y0.flip(-1)
                    # AMP covers the UNet only; the weight R and residual stay in fp32
                    # because exp(log R) routinely exceeds the fp16 range (65504).
                    with amp_autocast(args.amp):
                        loss_fn = dsm_loss_literal
                        loss = loss_fn(model, y0, sde, wname, stats=stats)
                    loss = loss.float()
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    ema.update(model)
                    hist.append(loss.item())
                    if (it + 1) % args.ckpt_every == 0:
                        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                                     "ema": ema.shadow, "it": it + 1, "bs": bs, "lr": lr,
                                     "args": vars(args)}, ck)

                clamped = stats["clamped"] / max(stats["count"], 1)
                final = float(np.mean(hist[-500:])) if hist else float("nan")
                print(f"  final loss {final:.4e}   clamped log R {clamped:.4f}   "
                      f"{time.time()-t0:.0f}s", flush=True)

                ema.copy_to(model)
                imgs = sample_in_chunks(model, sde, args.n_samples, device, y_mean,
                                        args.sample_steps, args.sample_chunk, args.shift)
                mu_g, sig_g = stats_fn(imgs)
                fd = calculate_frechet_distance(mu_g, sig_g, mu_r, sig_r)
                ent = class_entropy(clf, imgs, device)
                r = dict(fd=fd, entropy=ent, loss=final, clamped=clamped, bs=bs, lr=lr)
                grid_rows.append((wname, r))
                print(f"  Frechet {fd:.4f}   class entropy {ent:.3f} / {np.log(10):.3f}",
                      flush=True)
                grid(imgs, os.path.join(args.outdir, f"samples_{tag}.png"),
                     f"lognormal CIFAR-10, {wname}, bs {bs}, lr {lr:.0e}  (FD {fd:.2f})")
                save_atomic({"model": model.state_dict(), "ema": ema.shadow,
                             "it": args.iters, "bs": bs, "lr": lr,
                             "args": vars(args)}, ck)
                if wname not in results or fd < results[wname]["fd"]:
                    results[wname] = r
        print(f"  best: bs {results[wname]['bs']}, lr {results[wname]['lr']:.0e}, "
              f"Frechet {results[wname]['fd']:.4f}", flush=True)

    with open(os.path.join(args.outdir, "ablation_bs_lr.csv"), "w") as f:
        f.write("weighting,batch_size,lr,final_loss,frechet,entropy,clamped\n")
        for w, r in grid_rows:
            f.write(f"{w},{r['bs']},{r['lr']:g},{r['loss']:.6e},{r['fd']:.6g},"
                    f"{r['entropy']:.6f},{r['clamped']:.6f}\n")

    print("\n" + "=" * 93)
    print(f"Ablation over batch size x learning rate ({fid_name}; lower is better)")
    print("=" * 93)
    lookup = {(w, r["bs"], r["lr"]): r["fd"] for w, r in grid_rows}
    for wname in args.weights:
        print(f"\n{wname}")
        print("bs \\ lr".ljust(10) + "".join(f"{lr:>11.0e}" for lr in args.lr_grid))
        for bs in args.batch_size_grid:
            print(f"{bs:<10d}" + "".join(f"{lookup[(wname, bs, lr)]:>11.3f}"
                                         for lr in args.lr_grid))

    print("\n" + "=" * 93)
    print(f"{'weighting':<14s}{'best bs':>8s}{'best lr':>9s}{'final loss':>13s}"
          f"{fid_name:>21s}{'vs floor':>11s}{'entropy':>10s}{'clamped':>10s}")
    print("=" * 93)
    for w in args.weights:
        r = results[w]
        print(f"{w:<14s}{r['bs']:>8d}{r['lr']:>9.0e}{r['loss']:>13.4e}{r['fd']:>21.3f}"
              f"{r['fd'] / max(fd_floor, 1e-9):>10.1f}x{r['entropy']:>10.3f}"
              f"{r['clamped']:>10.4f}")
    print(f"{'real data':<14s}{'-':>8s}{'-':>9s}{'-':>13s}{fd_floor:>21.3f}{1.0:>10.1f}x"
          f"{class_entropy(clf, real, device):>10.3f}{'-':>10s}")
    if args.fid == "inception":
        print(f"\nFID over InceptionV3 pool3 (2048-d), n={args.n_samples}; "
              f"comparable with\npublished CIFAR-10 FID modulo the sample size "
              f"(published numbers use 50k).")
    else:
        print("\nFD over in-script CNN features, NOT Inception: ranks weightings "
              "only.")
    print(f"saved to {os.path.abspath(args.outdir)}/", flush=True)


if __name__ == "__main__":
    main()
