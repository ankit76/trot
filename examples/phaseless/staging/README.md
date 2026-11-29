# Stage and reuse a phaseless CCSD calculation

For the frozen-core water example, run the following commands from this directory.

```bash
python cisd.py
python afqmc.py
```

The first script runs RHF and CCSD on the CPU and writes `h2o_ccsd_modes.h5`
beside the script. With `compression=0.01`, staging selects modes separately
for the CISD guide and the PT-CCSD estimator. Each doubles matrix has a 1%
relative discarded Frobenius norm tolerance. The archive holds both mode sets
and the Hamiltonian. [Staging script](cisd.py)

The second script reads that archive. The driver tunes pair sampling on
equilibrated walkers before the PT-CCSD production measurements. To measure
the **same retained modes** deterministically, change the constructor to
`AFQMC.from_staged(STAGED_PATH, pair_sampling=False)`. Both choices reuse
the original CCSD calculation and mode factorization. Each run saves its
production samples to a unique NPZ under `samples/single_device/`.
[Single-device script](afqmc.py)

For multiple GPUs, place the archive beside the multi-GPU script and run
`python afqmc_multi_gpu.py`. It uses the same input and sampling settings
and saves under `samples/multi_gpu/`. [Multi-GPU script](afqmc_multi_gpu.py)

## Sharding details

`make_data_mesh()` distributes the total walker population across the visible
devices. Choose a walker count divisible by the number of devices. Each device
holds the full Hamiltonian. If the Cholesky vectors are too large for a
single GPU, `make_data_model_mesh(n_data=2, n_model=2)`
distributes both walkers and Cholesky vectors across four GPUs. See the
[runtime guide](../../../docs/afqmc_runtime.md#walker-chunks-and-model-sharding)
for details.
