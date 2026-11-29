"""Use a frozen-core CCSD calculation to guide and measure AFQMC for water."""

from pyscf import cc, gto, scf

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

mycc = cc.CCSD(mf)
mycc.frozen = 1  # Freeze the O 1s orbital in CCSD. AFQMC inherits this core.
mycc.kernel()
et = mycc.ccsd_t()  # for comparison
print(f"CCSD(T) total energy = {mycc.e_tot + et:.8f} Ha")

# The CISD guide supplies the overlap and force bias. PT-CCSD measures the energy.
af = AFQMC(mycc)
# af = AFQMC(mycc, estimator="cisd")  # Measure the CISD energy instead.
af.n_walkers = 100
af.n_eql_blocks = 20
af.n_blocks = 100
af.seed = 548280
energy, stderr = af.kernel(sample_dir="samples/ccsd_water/")
print(f"AFQMC energy = {energy:.8f} +/- {stderr:.8f} Ha")
