# Examples

## Phaseless AFQMC

- Set the walker population, time step, and block lengths, then read the energy, standard error, and production samples. [RHF water](phaseless/rhf.py)
- Use a frozen-core CCSD reference for the same molecule. The default measures PT-CCSD with a CISD guide. A one-line change measures CISD instead. [CCSD water](phaseless/cisd.py)
- Start from a UHF stability check and use a UCCSD reference with restricted walkers for a doublet. [Open-shell NH₂](phaseless/ucisd.py)
- Stage a compressed guide and estimator once, then reuse the archive on one or more devices. [Staged phaseless workflow](phaseless/staging/README.md)

## Free-projection AFQMC

The free-projection RHF example uses the same water geometry and basis and shows how to set the reference energy, time step, and number of trajectories. [RHF water](free_projection/rhf_fp.py) · [All free-projection examples](free_projection/)
