# Coupled-cluster measurement kernels

CISD and PT-CCSD measurements repeatedly contract a walker's Green function
with the two-body Cholesky vectors. The choice of dense doubles or retained
modes determines which contractions are available. The memory settings
determine how many vectors or occupied–virtual pairs are handled at once.
For choosing these representations in the public API, see
[coupled-cluster guides and estimators](cc_trials.md).

## Building and sharing the measurement contexts

A measurement context holds quantities that depend on the Hamiltonian and the
trial but are common to the walkers. One example is a half rotation, which
contracts a Cholesky vector with the occupied trial orbitals. Unrestricted
setup also needs a rotation into the beta orbital basis.

The shared setup helper transforms 64 Cholesky vectors at a time for UHF,
UCISD, UCISDT, and PT-UCCSD. It builds beta rotations, singles intermediates,
and occupied or Thouless half rotations. Restricted PT-CCSD mode setup uses
the same helper with groups of 256 for $C^\dagger L_\gamma$, where $C$
is the Thouless reference. Setup operates on local model shards, writes each
batch into the output, and disables GPU autotuning in the setup compilation
to avoid workspace for profiling full inputs. The full beta-basis Cholesky
array still occupies device memory. Production energy has its own batch size.
See [the setup contractions](../trot/meas/chol_setup.py).

A dense or mode PT-UCCSD estimator can share the guide's beta-basis Cholesky
array when their beta orbital matrices agree exactly. Each keeps its own
occupied or Thouless half rotation. The driver calls the optional
`EstimatorOps.build_estimator_ctx_from_guide` hook when constructing a context.
A supplied estimator context is used directly. A different beta basis requires
its own transformation. The compiled block scanner preserves shared inputs so
the automatic walker chunk selector counts each shared buffer once.

## Dense contractions

**Restricted PT-CCSD.** The dense estimator factors the transition Green
function as $G = C R$, where $R$ has shape $(n_{\rm occ}, n_{\rm orb})$.
It precomputes $C^T L_\gamma$ once, using the dense kernel's transpose
convention. Exchange then uses occupied-space matrices. The remaining
per-vector Green–Cholesky products have shape $(n_{\rm occ}, n_{\rm orb})$.
The full Green function and doubles correction are built once per walker.

With double-precision input and `mixed_precision=True`, the large two-body
$T_2$ contractions use float32/complex64. Green functions, Green–Cholesky
products, HF exchange, the overlap component, one-body terms, Coulomb dot
products, reductions, and the connected-energy subtraction retain input
precision. Real factors contract separately with the real and imaginary parts
of the Green function. `mixed_precision=False` uses input precision throughout.
The high-memory kernel processes all vectors together. The low-memory kernel
processes `chol_batch_size` at a time (default 64), padding only a partial
final group. Both can be combined with walker chunking.
See [the dense restricted estimator](../trot/meas/ptccsd.py).

**Unrestricted CISD and PT-UCCSD.** For restricted and unrestricted walkers,
the dense local-energy factories accept `memory_mode="low", chol_batch_size=64`.
The default `"high"` path contracts all vectors together. A batch size of one
gives single-vector processing. Dense combined-$K$ UCISD uses the spin-block
kernel for its low-memory local energy. Configure these paths with
`make_ucisd_meas_ops` or `make_ptuccsd_estimator_ops`.

Real UCISD doubles act on the real and imaginary Green-function parts
separately in full-precision overlaps and dense measurements. Dense PT-UCCSD
uses the same doubles helper. In low-memory mode, when a dtype conversion is
needed, the helper slices the contracted occupied–virtual dimension into
groups of at most 1,024 pairs before casting. These slices are independent of
the Cholesky batches and avoid keeping a full float32 doubles copy live.
Half-rotated traces and PT exchange also split the real and imaginary products
in full precision. The high-memory path uses unsliced doubles applications.
See [the doubles contractions](../trot/trial/doubles_contract.py) and
[the dense unrestricted estimator](../trot/meas/ptuccsd.py).

## Force bias with compact virtual spaces

For a restricted CISD mode trial, the force-bias correction needs only
`nocc_full + nvir_fno` orbital rows. The occupied count includes frozen trial
occupied orbitals. The kernel contracts those rows against the matching
Cholesky slice and keeps the other orbital dimension full.

Dense combined-$K$ and mode UCISD use `nocc_spin + nvir_fno_spin` rows
separately in the alpha and beta bases. The contractions read matching slices
of `ham.chol` and the stored `chol_b`, avoiding a full beta-to-alpha rotation
of the correction for each walker. This matters when the two spins retain
different numbers of virtuals. See [UCISD force bias](../trot/meas/ucisd.py)
and its [mode implementation](../trot/meas/ucisd_modes.py).

Dense and compressed UCISD guides and the factorized exponential PT-UCCSD guide
cast Cholesky vectors inside batches (default 64) and contract real and imaginary
parts separately. The shared residual-energy contraction uses the same policy.
On a model mesh the batches are local. Low-memory doubles loops and the shared
force-bias helper use the same flat view for complete batches and the final
partial batch. Optimization boundaries keep casts and layout changes on the
extracted batch. Indexing the tail from a different full-tensor view can make
XLA transpose or allocate profiling buffers for the entire tensor.
See [the Cholesky contraction helper](../trot/meas/chol_contract.py).

## PT energy with retained modes

For restricted PT-CCSD let $C$ be the occupied Thouless reference, $H$ the
half Green function, and $S_v$ the selector for retained virtual orbitals.
With $H_v$ denoting the corresponding columns of $H$, the virtual complement
can be written as

$$
B=[C^*,S_v], \qquad
P=B\begin{pmatrix} H_v \\ -I \end{pmatrix}.
$$

The kernel stores `greenp_coeff` and `t2_left_coeff` in this basis. If $o$
orbitals are occupied and $v$ virtuals are retained, their shapes are
$(o+v,v)$ and $(o+v,o)$. The physical doubles correction is
`B @ t2_left_coeff @ half_green`. The kernel applies these factors directly.
This representation also covers complex occupied gauges and references with
components outside the retained virtual space.

For each Cholesky vector $L_\gamma$, the reference energy already needs
$R_\gamma = (C^\dagger L_\gamma)H^T$. Its transpose supplies the occupied
part of the next contraction,

$$
H L_\gamma^T B =
\big[R_\gamma^T,\; H L_\gamma[v,:]^T\big].
$$

Only the retained virtual rows of $L_\gamma$ enter the additional product.
Deterministic evaluation, calibration, and global or local pair sampling all
use this kernel. See [the restricted mode estimator](../trot/meas/ptccsd_modes.py).

PT-UCCSD applies the same representation independently to each spin.
`greenp_coeff_a/b` has shape $(o_s+v_s,v_s)$ for spin $s$, and
`combo2_coeff_a/b` has shape $(o_s+v_s,o_s)$ and includes the factor of two
in the doubles correction. The physical correction is
`B_spin @ combo2_coeff_spin @ half_green_spin`. Both production memory modes
reuse the occupied reference contractions and share the retained-virtual
Green–Cholesky products between the connected energy terms. The combined
mode application couples alpha and beta amplitudes. Full orbital-square
corrections are unnecessary, even though the walkers and Hamiltonian span the
full orbital space. See [the unrestricted mode estimator](../trot/meas/ptuccsd_modes.py).
