# GLInT: Geometric Learnable Invariants Transformer

This repository contains the code and experiments accompanying the [_Symmetry Fingerprinting with Learnable Invariants Transformers_](https://arxiv.org/abs/2611.20150) paper.

GLInT is a transformer architecture that processes _geometric tokens_ rather than vector tokens.
This enables provable equivariance as well as _soft equivariance_, where the model itself learns what symmetries are relevant from the data.
After training we can measure the relevance of these symmetries, a process we call _symmetry fingerprinting_.

![GLInT workflow](glint-workflow.png)

A GLInT block includes an _invariant embedder_ network (InvEmb) that learns relevant geometric invariants from a given set of universal pair-wise invariants $\iota(g_i,g_j)$.
The pair-wise invariants are reduced to a token-wise mixed embedding

$$
w_i = \frac{\alpha}{N} \sum_{j=1}^N \text{InvEmb}(\iota(g_i,g_j) + \sigma\varepsilon) + \beta u_i,
$$


which is fed into a standard attention mechanism.
The learnable noise level $\sigma$ controls the amount of noise $\varepsilon$ that is added per invariant channel to ensure the model only picks up on relevant geometric relationships and disregards irrelevant ones.

![GLInT Block](glint-block.svg)

## Getting started

We assume you use Linux or WSL on Windows.
We use the [`uv`](https://docs.astral.sh/uv/) package and project manager, install via
```console
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Then go to the repository's root and do
```console
uv sync
```
to set up the `ssvm-glint` project environment with CUDA 13 support (the default).

For CPU-only, CUDA 11 or CUDA 12 support, replace the default `cu13` dependency group:
```console
uv sync --no-group cu13 --group {cpu|cu11|cu12}
```
Note that a later plain `uv sync` or `uv run` switches the environment back to CUDA 13.
Either pass the same `--no-group cu13 --group ...` flags to every `uv run`, or skip the automatic sync after the initial `uv sync`:
```console
export UV_NO_SYNC=1
```

## Project layout

```
src/ssvm_glint/        installable package (`uv sync` installs it in editable mode)
    exp.py, polar.py   Lie group maths (exponentials, polar decomposition)
    tokens.py          geometric tokens (AffPlus2Tokens)
    glint.py, vit.py   GLInT and the ViT baseline
    splatting/         higher order Gaussian splatter
    config.py          experiment configuration loading and printing
    data.py            datasets and dataloaders
    training.py        generic training loop
scripts/               command line entry points
configs/               TOML configuration files for the scripts
tests/                 pytest suite, run with `uv run pytest`
```

## Splatting

The higher order Gaussian splatter in `src/ssvm_glint/splatting` is based on [Victor Klomp's Bachelor project](https://github.com/SuperVK/sparse-image-repr-bep). 
You can see a demo in action by running `uv run python -m ssvm_glint.splatting.g3splatter`.
To splat the MNIST dataset run `uv run scripts/splat.py configs/mnist-g3splat16.toml`.
The `mnist-g3splat16.toml` file contains the splatter configuration as used in the paper.

## Training

To train a model run `uv run scripts/train.py configs/glint-mnist.toml` (or `configs/vit-mnist.toml` for the ViT baseline).


## Cite

```biblatex
@misc{smets2026symmetryfingerprinting,
      title={Symmetry Fingerprinting with Geometric Learnable Invariants Transformers}, 
      author={Bart M. N. Smets and Gijs Bellaard and Pieter Wils},
      year={2026},
      eprint={2611.20150},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.20150}, 
}
```