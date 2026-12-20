# Heteroscedasticity of Denoising Score Matching with Generalised Smooth Noise

Code for the paper *Heteroscedasticity of Denoising Score Matching with Generalised Smooth Noise*
(TMLR, 2026). [Paper link](https://openreview.net/forum?id=3de2sMosyY)

## Setup

```bash
conda env create -f environment-lognormal.yml
conda activate lognormal-diffusion
python env_check.py        # checks the GPU, the log-normal reduction and the Inception model
```

Edit the PyTorch `--extra-index-url` in `environment-lognormal.yml` to match your CUDA driver.

## Log-normal diffusion

Multiplicative noise `x_t = x_0 * exp(sigma_t * eps)`. Each script trains one model per weighting
over a batch-size x learning-rate grid, then reports sample quality.

Weightings (`--weights`): `approx_xt` (ours, first-order approximation `sigma_t^2 x_t^2`), `fisher_t`
(ours, noise-level average), `none`, `sigma2`, `var_x0`, `yspace` (Gaussian DSM in log space,
reference). All are run by default.

### Swiss roll

```bash
python lognormal_swissroll.py --iters 150000 --sigma-max 3 \
    --batch-size-grid 32 128 1024 --lr-grid 2e-3 2e-4 2e-5 \
    --n-samples 10000 --sample-steps 500 --outdir outputs_swissroll
```

### MNIST

Download the data first:

```bash
for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
    wget -P data https://ossci-datasets.s3.amazonaws.com/mnist/$f-ubyte.gz
done
```

```bash
python lognormal_mnist.py --iters 150000 \
    --batch-size-grid 64 128 256 --lr-grid 2e-3 2e-4 2e-5 --outdir outputs_mnist
```

### CIFAR-10

CIFAR-10 is downloaded automatically to `./data` (set `CIFAR_DATA_DIR` to use another location).

```bash
python lognormal_cifar.py --iters 150000 --sigma-max 70 \
    --batch-size-grid 64 128 256 --lr-grid 2e-3 2e-4 2e-5 \
    --n-samples 10000 --sample-steps 500 --outdir outputs_cifar
```

The full grid is slow on one GPU. To split it, run one weighting or one grid point per process,
for example:

```bash
python lognormal_cifar.py --weights approx_xt --batch-size-grid 128 --lr-grid 2e-4 \
    --iters 150000 --sigma-max 70 --n-samples 10000 --sample-steps 500 \
    --outdir outputs_cifar/approx_xt_bs128_lr2e-4
```

Add `--resume <outdir>/ckpt_<tag>.pt` to continue an interrupted run.

## Higher Order DSM

```bash
# Second order DSM experiment sweep
python gmm_second_order.py --iters 250000 --seeds 0 1 2 \
  --batch-size 32 128 512 --lr 1e-3 2e-4 5e-5

# Parameter variance of the B-spline estimator
python gmm_second_order_variance.py --n-grid 1000 10000 100000 --reps 200
```

## Citation

```bibtex

```
