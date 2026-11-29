"""Prepare the frozen-core CCSD water Hamiltonian, guide, and estimator on the CPU."""

from pyscf import cc, gto, scf

from trot.staging import stage

mol = gto.M(
    atom="""
    O        0.0000000000      0.0000000000      0.0000000000
    H        0.9562300000      0.0000000000      0.0000000000
    H       -0.2353791634      0.9268076728      0.0000000000
    """,
    basis="6-31g",
    verbose=5,
)

mf = scf.RHF(mol)
mf.kernel()

mycc = cc.CCSD(mf)
mycc.frozen = 1  # O 1s core, as in the phaseless CCSD water example
mycc.kernel()

# Staging builds the CISD guide modes from CI doubles and the PT-CCSD modes
# from connected CC doubles. Both sets are saved alongside the Hamiltonian.
# Compression refers to the doubles mode matrices, controlling the relative discarded Frobenius norm.
stage(mycc, cache="h2o_ccsd_modes.h5", compression=0.01)
print("Staged Hamiltonian and CC modes: h2o_ccsd_modes.h5")
