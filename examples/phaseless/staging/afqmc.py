"""Run PT-CCSD AFQMC with the modes prepared by cisd.py."""

from trot import AFQMC

af = AFQMC.from_staged("h2o_ccsd_modes.h5")
# af = AFQMC.from_staged("h2o_ccsd_modes.h5", pair_sampling=False)  # Same modes, deterministic measurement
af.n_walkers = 200
af.n_eql_blocks = 20
af.n_blocks = 200
af.seed = 42

energy, stderr = af.kernel(sample_dir="samples/single_device")
print(f"Water PT-CCSD AFQMC energy = {energy:.8f} +/- {stderr:.8f} Ha")
