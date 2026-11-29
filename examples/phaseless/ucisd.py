"""Use an unrestricted CCSD reference and restricted walkers for doublet NH2."""

from pyscf import cc, gto, scf

from trot import AFQMC

mol = gto.M(
    atom="""
    N  -1.67119571   -1.44021737    0.00000000
    H  -2.12619571   -0.65213425    0.00000000
    H  -0.76119571   -1.44021737    0.00000000
    """,
    spin=1,
    basis="6-31g",
    verbose=5,
)

mf = scf.UHF(mol)
mf.kernel()
mo1 = mf.stability()[0]
dm1 = mf.make_rdm1(mo1, mf.mo_occ)
mf = mf.run(dm1)
mf.stability()

mycc = cc.UCCSD(mf)
mycc.frozen = 1  # Freeze the N 1s orbital in UCCSD. AFQMC inherits this core.
mycc.kernel()

af = AFQMC(mycc)
af.n_walkers = 100
af.n_blocks = 100
energy, stderr = af.kernel(sample_dir="samples/uccsd_nh2/")
print(f"NH2 PT-CCSD AFQMC energy = {energy:.8f} +/- {stderr:.8f} Ha")
