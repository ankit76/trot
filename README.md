<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="logo_light.svg">
    <img alt="TROT" src="logo_light.svg" width="400">
  </picture>
  <br>
  <em><b>T</b>rotter-propagated <b>R</b>andom <b>O</b>rbital <b>T</b>rajectories</em>
</p>

An end-to-end differentiable Auxiliary Field Quantum Monte Carlo (AFQMC) code based on Jax.

## Usage

Trot requires Python 3.11 or newer. Install it with pip.

```
  pip install .
```

On Linux with an NVIDIA GPU and a CUDA 12-compatible driver, install the GPU extra.

```
  pip install '.[gpu]'
```

CPU calculations are only parallelized with multithreading (no MPI).

Trot uses PySCF for electronic integral evaluation. See the [examples](examples/README.md) for usage instructions and example workflows.
