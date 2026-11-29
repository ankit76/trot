"""Run phaseless AFQMC for water with an RHF guide and read the energy."""

from pyscf import gto, scf

from trot import AFQMC

mol = gto.M(
    atom="""
    O        0.0000000000      0.0000000000      0.0000000000
    H        0.9562300000      0.0000000000      0.0000000000
    H       -0.2353791634      0.9268076728      0.0000000000
    """,
    basis="6-31g",
    verbose=3,
)

mf = scf.RHF(mol)
mf.kernel()

af = AFQMC(
    mf,
    n_walkers=200,
    dt=0.005,  # Imaginary time per propagation step
    n_blocks=200,  # Number of blocks
    seed=42,
)
# each block contains 50 propagation steps of size dt followed by a measurement
energy, stderr = af.kernel(sample_dir="samples/rhf_water/")
print(f"RHF-guide AFQMC energy = {energy:.8f} +/- {stderr:.8f} Ha")

# The RHF result starts with the initial estimate and equilibration blocks.
# The remaining entries are the production blocks kept in the final analysis.
result = af.qmc_result
block_energies = result.block_energies
block_weights = result.block_weights
# The NPZ in "samples/rhf_water/" contains all raw production blocks under "energies" and "weights".
