"""Verify a fresh environment before committing to a long run.

    python env_check.py

Checks, in order of how annoying they are to discover mid-run:
  1. package versions and Python version
  2. CUDA device, capability, and free memory
  3. the R-factor reduction (the central algebraic claim) in both parameterisations
  4. a UNet forward/backward at the real CIFAR sigma_max, for every weighting
  5. AMP numerics, which is where fp16 range problems would show up
  6. InceptionV3 for FID
  7. presence of the MNIST / CIFAR data

Exit code 0 means everything needed for lognormal_cifar.py is in place.
"""

import importlib
import os
import sys

FAIL = []


def check(name, fn, fatal=True):
    try:
        msg = fn()
        print(f"  [ ok ] {name}: {msg}")
        return True
    except Exception as e:                                   # noqa: BLE001
        print(f"  [{'FAIL' if fatal else 'warn'}] {name}: {type(e).__name__}: {e}")
        if fatal:
            FAIL.append(name)
        return False


def main():
    print("=" * 72)
    print("environment check for the lognormal diffusion experiments")
    print("=" * 72)

    print(f"\npython {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info < (3, 9):
        FAIL.append("python>=3.9")
        print("  [FAIL] python 3.9+ required by recent torch")

    print("\npackages")
    for mod in ["numpy", "scipy", "matplotlib", "tqdm", "torch", "torchvision",
                "pytorch_fid"]:
        check(mod, lambda m=mod: getattr(importlib.import_module(m),
                                         "__version__", "(no __version__)"))

    import torch

    print("\ncuda")

    def _cuda():
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False")
        i = torch.cuda.current_device()
        p = torch.cuda.get_device_properties(i)
        try:                                   # mem_get_info is torch >= 1.10
            free, total = torch.cuda.mem_get_info(i)
            mem = f"{free/2**30:.1f}/{total/2**30:.1f} GiB free"
        except AttributeError:
            mem = f"{p.total_memory/2**30:.1f} GiB total"
        return f"{p.name}, sm_{p.major}{p.minor}, {mem}"

    has_cuda = check("device", _cuda, fatal=False)

    print("\nalgebra: the R-factor reduction")
    from lognormal_common import WEIGHTS, LogNormalVESDE, verify_reduction

    def _reduction():
        for smax in (3.0, 70.0):
            verify_reduction(LogNormalVESDE(0.01, smax), verbose=False)
        return f"holds for {WEIGHTS} at sigma_max in (3, 70), both parameterisations"

    check("verify_reduction", _reduction)

    print("\nmodel: forward/backward at the CIFAR sigma_max")
    from lognormal_common import dsm_loss
    from lognormal_cifar import CifarUNet, amp_autocast, amp_grad_scaler

    dev = torch.device("cuda" if has_cuda else "cpu")
    sde = LogNormalVESDE(0.01, 70.0)
    model = CifarUNet(sde, ch=32, num_res=1, y_mean=-1.0, y_std=0.6).to(dev)
    y0 = torch.log(0.1 + 0.9 * torch.rand(4, 3, 32, 32, device=dev))

    def _one(w):
        model.space = "y" if w == "yspace" else "x"
        loss = dsm_loss(model, y0, sde, w)
        model.zero_grad()
        loss.backward()
        g = torch.cat([p.grad.reshape(-1) for p in model.parameters()
                       if p.grad is not None]).norm()
        if not (torch.isfinite(loss) and torch.isfinite(g)):
            raise RuntimeError(f"non-finite loss={loss.item()} grad={g.item()}")
        return f"loss {loss.item():.3e}  grad {g.item():.3e}"

    for w in WEIGHTS:
        check(f"dsm_loss[{w}]", lambda w=w: _one(w))

    if has_cuda:
        print("\namp: fp16 range (exp(log R) overflows fp16, so the loss must be fp32)")

        def _amp():
            model.space = "x"
            scaler = amp_grad_scaler(True)
            with amp_autocast(True):
                loss = dsm_loss(model, y0, sde, "approx_xt")
            loss = loss.float()
            model.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(torch.optim.SGD(model.parameters(), lr=0.0))
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite AMP loss")
            return f"loss {loss.item():.3e} finite, dtype {loss.dtype}"

        check("autocast + GradScaler", _amp, fatal=False)

    print("\nFID feature extractor")

    def _incep():
        from pytorch_fid.inception import InceptionV3
        net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
        with torch.no_grad():
            f = net(torch.rand(2, 3, 32, 32, device=dev))[0]
        return f"InceptionV3 pool3 -> {tuple(f.shape)}"

    check("inception", _incep, fatal=False)

    print("\ndata")
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "data")
    for name, path, howto in [
        ("MNIST", os.path.join(data, "train-images-idx3-ubyte.gz"),
         "curl -sSLO --output-dir data "
         "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz"),
        ("CIFAR-10", os.path.join(data, "cifar-10-batches-py"),
         "curl -sSL -o data/cifar-10-python.tar.gz "
         "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz "
         "&& tar xzf data/cifar-10-python.tar.gz -C data"),
    ]:
        if os.path.exists(path):
            print(f"  [ ok ] {name}: {path}")
        else:
            print(f"  [warn] {name}: missing. Fetch with:\n           {howto}")

    print("\n" + "=" * 72)
    if FAIL:
        print(f"FAILED: {', '.join(FAIL)}")
        sys.exit(1)
    print("all required checks passed")
    if not has_cuda:
        print("(no GPU visible -- fine for a syntax check, not for training)")
    sys.exit(0)


if __name__ == "__main__":
    main()
