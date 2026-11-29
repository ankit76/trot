"""Run the same staged water calculation with walkers distributed across devices."""

from trot import AFQMC
from trot.sharding import make_data_mesh

af = AFQMC.from_staged("h2o_ccsd_modes.h5")
af.n_walkers = 200  # Total population across devices
af.n_eql_blocks = 20
af.n_blocks = 200
af.seed = 42

# Each device carries a share of the walkers and a full copy of the Hamiltonian.
mesh = make_data_mesh()

energy, stderr = af.kernel(mesh=mesh, sample_dir="samples/multi_gpu")
print(f"Water PT-CCSD AFQMC energy = {energy:.8f} +/- {stderr:.8f} Ha")
