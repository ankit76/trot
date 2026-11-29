from __future__ import annotations

from .config import configure_once

configure_once()

import copy
import dataclasses
import shutil
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal, Union, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

print = partial(print, flush=True)

from jax.sharding import Mesh

from . import staging
from .cisd_workflow import (
    CcModeConfig,
    CisdWorkflowConfig,
    _CcOptions,
    PreparedCisdModes,
    prepare_cisd_modes,
    _store_prepared_modes,
)
from .core.system import WalkerKind
from .driver import QmcResult
from .prop.types import QmcParams, QmcParamsBase, QmcParamsFp, QmcParamsLno
from .runtime_provenance import print_runtime_provenance
from .setup import Estimator, Guide, Job
from .setup import make_estimator as make_estimator, make_guide as make_guide
from .setup import setup as setup_job
from .trial.builders import _mode_options
from .setup_fp import JobFp
from .setup_fp import setup_fp as setup_job_fp

# from .setup_lno import setup_lno as setup_job_lno
# from . import setup_lno
from .staging import StagedInputs, _is_cc_like
from .staging import dump as dump_staged
from .staging import load as load_staged
from .staging import stage as stage_inputs


def banner_afqmc() -> str:
    return r"""
    ████████╗██████╗  ██████╗ ████████╗
    ╚══██╔══╝██╔══██╗██╔═══██╗╚══██╔══╝
       ██║   ██████╔╝██║   ██║   ██║
       ██║   ██╔══██╗██║   ██║   ██║
       ██║   ██║  ██║╚██████╔╝   ██║
       ╚═╝   ╚═╝  ╚═╝ ╚═════╝    ╚═╝
  Trotter-propagated Random Orbital Trajectories
differentiable auxiliary-field quantum Monte Carlo
"""


def _frozen_cache_key(frozen: int | ArrayLike | None) -> int | tuple[int, ...] | None:
    if isinstance(frozen, np.ndarray):
        arr = np.asarray(frozen, dtype=np.int64).reshape(-1)
        return tuple(int(x) for x in arr)
    if isinstance(frozen, (list, tuple)):
        arr = np.asarray(frozen, dtype=np.int64).reshape(-1)
        return tuple(int(x) for x in arr)
    if frozen is None:
        return None
    if isinstance(frozen, (int, np.integer)):
        return int(frozen)
    raise TypeError(f"Unsupported frozen type for cache key: {type(frozen)}")


class Afqmc:
    """
    AFQMC driver object.

    Parameters
    ----------
    mf_or_cc : Any
        Mean-field or coupled-cluster object from which to build Hamiltonian and trial wavefunction.
    norb_frozen_core : int, optional
        Preferred name for the number of lowest occupied core orbitals removed from the AFQMC
        Hamiltonian.
    norb_frozen : int, optional
        Backward-compatible alias for ``norb_frozen_core``. For CC objects with integer
        ``cc.frozen``, this is inferred from ``cc.frozen``. For restricted CCSD objects with
        list-valued ``cc.frozen``, the trial-space frozen occupied/virtual blocks are inferred
        from ``cc.frozen`` while ``norb_frozen_core``/``norb_frozen`` control the occupied core
        orbitals removed from the AFQMC Hamiltonian.
    chol_cut : float, optional
        Cholesky decomposition cutoff, by default 1e-5
    cache : Union[str, Path], optional
        Path to cache file for staged inputs, by default None
    n_eql_blocks : int, optional
        Number of equilibration blocks if params is not provided, by default 20
    n_blocks : int, optional
        Number of production blocks if params is not provided, by default 200
    seed : int | None, optional
        Random seed if params is not provided, by default None
    dt : float | None, optional
        Time step if params is not provided, by default None
    n_walkers : int | None, optional
        Number of walkers if params is not provided, by default None
    n_chunk : int | None, optional
        Number of chunks if params is not provided, by default 1
    error_method : {"gamma", "blocking"} | None, optional
        Primary energy-error estimator. Both analyses are always evaluated;
        "gamma" is reported by default.
    guide, estimator : str or prepared role, optional
        Standard CCSD/UCCSD uses a CISD guide and a projected PT-CCSD energy.
        Select e.g. guide="hf", estimator="cisd", or use estimator="guide" for
        the guide's own local energy. Both roles can also be built separately.
    measure_guide_energy : bool, optional
        Measure the guide energy each block and use it for the population shift.
        Built-in projected estimators default to using their own block energy.
    guide_modes, estimator_modes : CcModeConfig, optional
        Independent host-side compression selections. Dense is the default.
    compression : float, optional
        Relative discarded doubles-norm tolerance for both eligible roles.
        For the production CC workflow use 0.01. Zero requests dense amplitudes.
    pair_sampling : bool, optional
        Tune walker–Cholesky sampling for eligible energy measurements.
        Defaults to on with positive compression and off for fresh dense inputs.
    cisd_workflow : CisdWorkflowConfig | None, optional
        Opt-in retained-mode and pair-sampled energy workflow for staged CISD
        or UCISD trials. Mode construction can be cached on a CPU node with
        :meth:`prepare_cisd_trial_cache`; pair-sampling is tuned after AFQMC
        equilibration.
    """

    params_cls = QmcParams
    job_cls = Job
    setup_fn = staticmethod(setup_job)

    def __init__(
        self,
        mf_or_cc: Any,
        *,
        norb_frozen_core: int | None = None,
        norb_frozen: int | None = None,
        chol_cut: float = 1e-5,
        cache: Union[str, Path] | None = None,
        n_eql_blocks: int | None = None,
        n_blocks: int | None = None,
        seed: int | None = None,
        dt: float | None = None,
        n_walkers: int | None = None,
        n_chunks: int | None = None,
        error_method: Literal["gamma", "blocking"] | None = None,
        cisd_workflow: CisdWorkflowConfig | None = None,
        guide: str | Guide | None = None,
        estimator: str | Estimator | None = None,
        measure_guide_energy: bool | None = None,
        guide_modes: CcModeConfig | None = None,
        estimator_modes: CcModeConfig | None = None,
        compression: float | None = None,
        pair_sampling: bool | None = None,
    ):
        self._obj = mf_or_cc
        self._cc: Any = None
        if isinstance(mf_or_cc, StagedInputs):
            self._scf = None
            self.source_kind = mf_or_cc.trial.source_kind
        elif _is_cc_like(mf_or_cc):
            self._cc = mf_or_cc
            self._scf = mf_or_cc._scf
            self.source_kind = "cc"
        else:
            self._scf = mf_or_cc
            self.source_kind = "mf"

        resolved_norb_frozen = staging._resolve_stage_frozen_arg(
            norb_frozen_core, norb_frozen, None
        )
        assert resolved_norb_frozen is None or isinstance(resolved_norb_frozen, int)
        self.norb_frozen_core = resolved_norb_frozen
        self.norb_frozen = resolved_norb_frozen
        self.chol_cut = float(chol_cut)
        self.cache = Path(cache).expanduser().resolve() if cache is not None else None
        self.overwrite_cache = False
        self.verbose = False

        self.walker_kind: WalkerKind | None = None  # resolved in kernel
        self.mixed_precision = True
        self.cisd_workflow = cisd_workflow
        self.guide = guide
        self.estimator = estimator
        self.measure_guide_energy = measure_guide_energy
        self.guide_modes = guide_modes
        self.estimator_modes = estimator_modes
        self.compression = compression
        self.pair_sampling = pair_sampling

        self.params: QmcParamsBase | None = None  # resolved in kernel
        defaults = self.params_cls()
        self.dt = defaults.dt if dt is None else dt
        self.n_walkers = defaults.n_walkers if n_walkers is None else n_walkers
        self.n_blocks = defaults.n_blocks if n_blocks is None else n_blocks
        self.seed = defaults.seed if seed is None else seed
        self.n_chunks = defaults.n_chunks if n_chunks is None else n_chunks
        if hasattr(defaults, "n_eql_blocks"):
            self.n_eql_blocks = defaults.n_eql_blocks if n_eql_blocks is None else n_eql_blocks
        if hasattr(defaults, "error_method"):
            self.error_method = defaults.error_method if error_method is None else error_method

        self._staged: StagedInputs | None = None
        self._job: Job | None = None
        self._job_settings: tuple | None = None
        self._cache_key: tuple | None = None

        self.e_tot: Any = None
        self.e_err: Any = None
        self.block_energies: Any = None
        self.block_weights: Any = None

    @property
    def staged(self) -> StagedInputs | None:
        return self._staged

    @property
    def job(self) -> Job | None:
        return self._job

    def _dump_params(self, params: QmcParamsBase) -> None:
        fields = dataclasses.fields(params)
        width = len(max(fields, key=lambda f: len(f.name)).name)
        print(f" {type(params).__name__}:")
        for field in fields:
            print(f"  {field.name:<{width}} = {getattr(params, field.name)}")
        print("")

    def _resolve_meas_cfg(self, job: Job) -> object | None:
        from .meas.cisd import get_cisd_meas_cfg
        from .meas.rhf import get_rhf_meas_cfg
        from .meas.ucisd import get_ucisd_k_meas_cfg

        for getter in (get_cisd_meas_cfg, get_ucisd_k_meas_cfg, get_rhf_meas_cfg):
            cfg = getter(job.meas_ops)
            if cfg is not None:
                return cfg
        return None

    def _dump_cfg(self, name: str, cfg: object) -> None:
        if not dataclasses.is_dataclass(cfg):
            print(f" {name:<15} = {cfg}")
            return

        print(f" {name:<15} = {type(cfg).__name__}")
        fields = dataclasses.fields(cfg)
        width = len(max(fields, key=lambda f: len(f.name)).name)
        for field in fields:
            value = getattr(cfg, field.name)
            if isinstance(value, type):
                value_str = value.__name__
            else:
                value_str = str(value)
            print(f"  {field.name:<{width}} = {value_str}")

    def dump_flags(self, job: Job) -> None:
        self._dump_flags_helper(job)

    def _dump_flags_helper(self, job: Job) -> None:
        meta = job.staged.meta
        src = meta["source_kind"]
        chol_cut = meta["chol_cut"]
        sys = job.sys
        nchol = job.ham_data.nchol
        params = job.params
        print("\n******** AFQMC ********")
        print(f" norb            = {sys.norb}")
        print(f" nelec_up        = {sys.nelec[0]}")
        print(f" nelec_dn        = {sys.nelec[1]}")
        print(f" nchol           = {nchol}")
        print(f" source_kind     = {src}")
        print(f" guide_kind      = {job.guide_kind}")
        print(
            f" estimator_kind  = {job.estimator.kind if job.estimator is not None else job.guide_kind}"
        )
        measure_guide = job.estimator is None or not job.estimator.ops.use_for_population_control
        print(f" measure_guide_energy = {measure_guide}")
        print(f" chol_cut        = {chol_cut:g}")
        print(f" cache           = {str(self.cache) if self.cache else None}")
        print(f" walker_kind     = {sys.walker_kind}")
        print(f" mixed_precision = {self.mixed_precision}\n")
        meas_cfg = self._resolve_meas_cfg(job)
        if meas_cfg is not None:
            self._dump_cfg("meas_cfg", meas_cfg)
            print("")
        if self.cisd_workflow is not None:
            self._dump_cfg("cisd_workflow", self.cisd_workflow)
        tolerance = meta.get("cc_options", {}).get("compression")
        if tolerance is not None and self.setup_fn is setup_job:
            print(f" compression     = {tolerance:g}")
        selections = self._mode_selections(job.staged)
        for role, family, selection in (
            ("guide", "cisd", selections["guide_modes"]),
            ("estimator", selections["estimator"], selections["estimator_modes"]),
        ):
            if selection is not None:
                key = selection.cache_key(job.staged.trial.kind, family)
                metadata = job.staged.prepared_modes[key].metadata
                print(
                    f" {role}_modes = {key}  rank={metadata['mode_rank']}  "
                    f"discarded_norm_fraction={metadata['discarded_norm_fraction']:.3e}"
                )
        if self.setup_fn is setup_job:
            print(
                f" guide_pair_sampling = {job.meas_ops.block_energy is not None and measure_guide}"
            )
            if job.estimator is not None:
                print(
                    f" estimator_pair_sampling = {job.estimator.ops.block_components is not None}"
                )
        self._dump_params(params)

    def _source_key(self) -> tuple:
        """Inputs that determine the Hamiltonian and original trial amplitudes."""
        cache_mtime = None
        if self.cache is not None and self.cache.exists():
            cache_mtime = self.cache.stat().st_mtime
        return (
            self.source_kind,
            _frozen_cache_key(self.norb_frozen_core),
            float(self.chol_cut),
            str(self.cache) if self.cache is not None else None,
            bool(self.overwrite_cache),
            cache_mtime,
        )

    def _key(self) -> tuple:
        return (
            self._source_key(),
            self.guide,
            self.estimator,
            self.compression,
            self.pair_sampling,
            self.guide_modes or (self.cisd_workflow.modes if self.cisd_workflow else None),
            self.estimator_modes,
        )

    def _mode_requests(self):
        return _mode_options(
            self.guide if self.setup_fn is setup_job else "custom",
            self.estimator if self.setup_fn is setup_job else "guide",
            self.guide_modes,
            self.estimator_modes,
            self.cisd_workflow,
            self.compression,
            self.pair_sampling,
        )

    def _mode_selections(self, source):
        requests = self._mode_requests()
        policy = _CcOptions.resolve(staging._saved_cc_options(source), **requests)
        return policy.selections(requests["guide"], requests["estimator"])

    def stage(self, *, force: bool = False) -> StagedInputs:
        """
        Compute or load HamInput/TrialInput.
        If cache is set and exists, loads unless overwrite_cache=True.
        """
        if isinstance(self.norb_frozen_core, (list, tuple, np.ndarray)):
            raise TypeError(
                "Array-valued frozen is reserved for LNO orbital-list staging; "
                "use AfqmcLnoFrag(..., frozen_orbitals=...)."
            )

        key = self._key()
        if self._staged is not None and self._cache_key == key and not force:
            return self._staged

        selections = self._mode_requests()
        archive = self.cache if self.cache is not None and self.cache.exists() else None
        if (
            self._staged is not None
            and self._cache_key is not None
            and key[0] == self._cache_key[0]
            and not force
        ):
            source = self._staged
            original = staging._saved_cc_options(archive or self._obj)
            if original != source.meta.get("cc_options"):
                # A cleared override inherits the original input's defaults.
                meta = dict(source.meta)
                meta.pop("cc_options", None)
                if original is not None:
                    meta["cc_options"] = original
                source = dataclasses.replace(source, meta=meta)
            staged = staging._prepare_stage_modes(
                source,
                **selections,
                verbose=self.verbose,
                persist=archive is not None and _is_cc_like(self._obj),
            )
        elif (self._obj is None and self.cache is not None) or (
            self.cache is None and isinstance(self._obj, (str, Path))
        ):
            source = self.cache if self.cache is not None else self._obj
            assert isinstance(source, (str, Path))
            staged = load_staged(source, **selections)
        elif self.cache is None and isinstance(self._obj, StagedInputs):
            staged = staging._prepare_stage_modes(
                self._obj, **selections, verbose=self.verbose, persist=False
            )
        else:
            staged = stage_inputs(
                self._obj,
                norb_frozen_core=self.norb_frozen_core,
                chol_cut=self.chol_cut,
                cache=self.cache,
                overwrite=self.overwrite_cache,
                verbose=self.verbose,
                **selections,
            )
        self._staged = staged
        self.source_kind = staged.trial.source_kind
        self._cache_key = self._key()
        self._job = None
        return staged

    def save_staged(self, path: Union[str, Path]) -> None:
        """Write current staged inputs to a single file cache."""
        staged = self.stage()
        destination = Path(path).expanduser().resolve()
        archive = self.cache or staged.source_path
        if archive is not None and archive.exists():
            if destination != archive:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(archive, destination)
            for prepared in staged.prepared_modes.values():
                _store_prepared_modes(destination, prepared, overwrite=False)
            defaults = staged.meta.get("cc_options")
            if defaults is not None and defaults != staging._saved_cc_options(destination):
                staging._write_cc_options(destination, defaults)
            return
        dump_staged(staged, destination)

    def prepare_cisd_trial_cache(
        self,
        path: Union[str, Path] | None = None,
        *,
        overwrite: bool = False,
    ) -> PreparedCisdModes:
        """Build and cache the configured CISD modes on the current host.

        The raw staged amplitudes remain canonical in ``trial/data`` and the
        derived modes are added below ``trial/derived`` in the same HDF5 file.
        Calling this immediately after the PySCF CC calculation keeps the
        factorization on the CPU preparation node. A later GPU-side
        :meth:`from_staged` call loads only the selected derived representation.
        """

        source = self._staged or self._obj
        if self._staged is None and self.cache is not None and self.cache.exists():
            source = self.cache
        modes = self._mode_selections(source)["guide_modes"]
        if modes is None:
            raise ValueError("prepare_cisd_trial_cache requires a CISD guide mode selection.")
        cache_path = Path(path).expanduser().resolve() if path is not None else self.cache
        if cache_path is None:
            raise ValueError(
                "prepare_cisd_trial_cache requires a path argument or Afqmc(cache=...)."
            )

        if cache_path.exists():
            prepared = prepare_cisd_modes(
                cache_path,
                modes,
                overwrite=overwrite,
                verbose=self.verbose,
            )
        else:
            staged = self.stage()
            prepared = prepare_cisd_modes(
                staged,
                modes,
                cache=cache_path,
                overwrite=overwrite,
                verbose=self.verbose,
            )

        if self.cache == cache_path and self._staged is not None:
            self._staged = dataclasses.replace(
                self._staged,
                prepared_modes={**self._staged.prepared_modes, prepared.cache_key: prepared},
            )
            self._cache_key = self._key()
            self._job = None
        return prepared

    # def load_staged(self, path: Union[str, Path]): -> StagedInputs:
    #    """Load staged inputs from a cache file and attach them to this object."""
    #    staged = load_staged(path)
    #    self._staged = staged
    #    self._cache_key = None
    #    self._job = None
    #    return staged

    def _validate_params(self, params: QmcParamsBase) -> QmcParamsBase:
        if isinstance(params, QmcParams) and params.error_method not in ("gamma", "blocking"):
            raise ValueError(
                "error_method must be either 'gamma' or 'blocking'; "
                f"received {params.error_method!r}"
            )
        return params

    def _make_params(self) -> QmcParamsBase:
        """
        Create QmcParams if user didn't provide one.
        """
        params_cls = self.params_cls

        if self.params is not None and isinstance(self.params, params_cls):
            params = self.params
        elif self.params is not None and not isinstance(self.params, params_cls):
            raise TypeError(
                f"Expected type {params_cls.__name__} for self.params, but received '{type(self.params)}'"
            )
        else:
            kwargs: dict[str, Any] = {}
            for field in dataclasses.fields(params_cls):
                if hasattr(self, field.name):
                    val = getattr(self, field.name)
                    if val is not None:
                        kwargs[field.name] = val

            params = params_cls(**kwargs)

        return self._validate_params(params)

    def build_job(
        self,
        *,
        force: bool = False,
        trial_data: Any = None,
        trial_ops: Any = None,
        meas_ops: Any = None,
        prop_ops: Any = None,
        block_fn: Callable[..., Any] | None = None,
        prop_kwargs: dict[str, Any] | None = None,
        mesh: Mesh | None = None,
    ) -> Job:
        """
        Assemble a runnable Job from current settings and staged inputs.
        """
        staged = self.stage()
        settings = (
            self.guide,
            self.estimator,
            self.measure_guide_energy,
            self.guide_modes,
            self.estimator_modes,
            self.cisd_workflow,
            self.compression,
            self.pair_sampling,
            self.walker_kind,
            self.mixed_precision,
        )
        overrides = (trial_data, trial_ops, meas_ops, prop_ops, block_fn, prop_kwargs)
        if (
            self._job is not None
            and not force
            and self._job_settings == settings
            and all(value is None for value in overrides)
            and (mesh is None or self._job.mesh is mesh)
        ):
            return self._job

        qmc_params = self._make_params()
        self.params = qmc_params

        setup_kwargs: dict[str, Any] = {}
        if self.cisd_workflow is not None:
            if self.setup_fn is not setup_job:
                raise ValueError("cisd_workflow is currently supported only by standard AFQMC.")
            setup_kwargs["cisd_workflow"] = self.cisd_workflow

        if self.setup_fn is setup_job:
            setup_kwargs.update(
                guide=self.guide,
                estimator=self.estimator,
                measure_guide_energy=self.measure_guide_energy,
                guide_modes=self.guide_modes,
                estimator_modes=self.estimator_modes,
                compression=self.compression,
                pair_sampling=self.pair_sampling,
            )

        job = self.setup_fn(
            staged,
            walker_kind=self.walker_kind,
            mesh=mesh,
            mixed_precision=self.mixed_precision,
            params=cast(Any, qmc_params),
            trial_data=trial_data,
            trial_ops=trial_ops,
            meas_ops=meas_ops,
            prop_ops=prop_ops,
            block_fn=block_fn,
            prop_kwargs=prop_kwargs,
            **setup_kwargs,
        )
        self._job = job
        self._job_settings = settings
        return job

    def _coerce_result(self, value: Any) -> Any:
        return float(value)

    def kernel(self, **driver_kwargs: Any) -> tuple[Any, Any]:
        """Run AFQMC and return ``(e_tot, e_err)``.

        For standard importance-sampled AFQMC, ``e_err`` uses ``error_method``
        (the Gamma method by default).  Both Gamma and blocking estimates and
        their diagnostics are retained on ``self.qmc_result``.
        """
        print(banner_afqmc())
        print_runtime_provenance()
        mesh = driver_kwargs.get("mesh")
        job = self.build_job(mesh=mesh)
        self.dump_flags(job)

        qmc_result = job.kernel(**driver_kwargs)

        e_tot = float(qmc_result.mean_energy)
        e_err = float(qmc_result.stderr_energy)

        self.e_tot, self.e_err = e_tot, e_err
        self.qmc_result = qmc_result

        return e_tot, e_err

    run = kernel

    @classmethod
    def _from_staged_common(cls, path: Union[str, Path], **kwargs: Any):
        cache_path = Path(path).expanduser().resolve()
        selections = _mode_options(
            kwargs.get("guide") if cls.setup_fn is setup_job else "custom",
            kwargs.get("estimator") if cls.setup_fn is setup_job else "guide",
            kwargs.get("guide_modes"),
            kwargs.get("estimator_modes"),
            kwargs.get("cisd_workflow"),
            kwargs.get("compression"),
            kwargs.get("pair_sampling"),
        )
        staged = load_staged(cache_path, **selections)
        meta = staged.meta

        af = cls(
            None,
            norb_frozen_core=meta["frozen"],
            chol_cut=meta["chol_cut"],
            cache=cache_path,
            **kwargs,
        )
        af._staged = staged
        af.source_kind = meta["source_kind"]
        af._cache_key = af._key()
        return af

    @classmethod
    def from_staged(
        cls,
        path: Union[str, Path],
        *,
        n_eql_blocks: int | None = None,
        n_blocks: int | None = None,
        seed: int | None = None,
        dt: float | None = None,
        n_walkers: int | None = None,
        n_chunks: int = 1,
        error_method: Literal["gamma", "blocking"] | None = None,
        cisd_workflow: CisdWorkflowConfig | None = None,
        guide: str | Guide | None = None,
        estimator: str | Estimator | None = None,
        measure_guide_energy: bool | None = None,
        guide_modes: CcModeConfig | None = None,
        estimator_modes: CcModeConfig | None = None,
        compression: float | None = None,
        pair_sampling: bool | None = None,
    ) -> Afqmc:
        """
        Returns a new AFQMC object from a previously staged calculations
        (using save_staged method). The number of frozen core orbitals, norb_frozen_core
        (legacy alias ``norb_frozen``),
        and the cholesky decomposition threshold, chol_cut, cannot be changed.
        Parameters
        ----------
        path: str, pathlib.Path
        The other parameters are identical to the ones in the AFQMC class.
        """
        return cls._from_staged_common(
            path,
            n_eql_blocks=n_eql_blocks,
            n_blocks=n_blocks,
            seed=seed,
            dt=dt,
            n_walkers=n_walkers,
            n_chunks=n_chunks,
            error_method=error_method,
            cisd_workflow=cisd_workflow,
            guide=guide,
            estimator=estimator,
            measure_guide_energy=measure_guide_energy,
            guide_modes=guide_modes,
            estimator_modes=estimator_modes,
            compression=compression,
            pair_sampling=pair_sampling,
        )


class AfqmcFp(Afqmc):
    params_cls = QmcParamsFp
    job_cls = JobFp
    setup_fn = staticmethod(setup_job_fp)

    def __init__(
        self,
        mf_or_cc: Any,
        *,
        norb_frozen_core: int | None = None,
        norb_frozen: int | None = None,
        chol_cut: float = 1e-5,
        cache: Union[str, Path] | None = None,
        n_blocks: int | None = None,
        seed: int | None = None,
        dt: float | None = None,
        n_prop_steps: int | None = None,
        n_walkers: int | None = None,
        n_chunks: int = 1,
        ene0: float | None = None,
        n_traj: int | None = None,
    ):
        super().__init__(
            mf_or_cc,
            norb_frozen_core=norb_frozen_core,
            norb_frozen=norb_frozen,
            chol_cut=chol_cut,
            cache=cache,
            n_eql_blocks=None,
            n_blocks=n_blocks,
            seed=seed,
            dt=dt,
            n_walkers=n_walkers,
            n_chunks=n_chunks,
        )
        defaults = self.params_cls()
        self.n_prop_steps = defaults.n_prop_steps if n_prop_steps is None else n_prop_steps
        self.n_traj = defaults.n_traj if n_traj is None else n_traj
        self.ene0 = ene0

    def _validate_params(self, params: QmcParamsBase) -> QmcParamsBase:
        assert isinstance(params, QmcParamsFp)
        if params.ene0 is None:
            raise ValueError(
                "The value of the parameter 'ene0' must be set, typically with SCF or CC energy."
            )
        return params

    def _coerce_result(self, value: Any) -> Any:
        return value

    def kernel(self, **driver_kwargs: Any) -> tuple[Any, Any]:
        """
        Runs AFQMC, returns (e_tot, e_err), and stores samples.
        """
        print(banner_afqmc())
        print_runtime_provenance()
        mesh = driver_kwargs.get("mesh")
        job = self.build_job(mesh=mesh)
        self.dump_flags(job)

        qmc_result = job.kernel(**driver_kwargs)

        e_tot = qmc_result.mean_energy
        e_err = qmc_result.stderr_energy

        self.qmc_result = qmc_result

        return e_tot, e_err

    run_fp = kernel

    @classmethod
    def from_staged(
        cls,
        path: Union[str, Path],
        *,
        n_blocks: int | None = None,
        seed: int | None = None,
        dt: float | None = None,
        n_prop_steps: int | None = None,
        n_walkers: int | None = None,
        n_chunks: int = 1,
    ) -> AfqmcFp:
        """
        Returns a new AFQMC object from a previously staged calculations
        (using save_staged method). The number of frozen core orbitals, norb_frozen_core
        (legacy alias ``norb_frozen``),
        and the choliesky decomposition threshold, chol_cut, cannot be changed.
        Parameters
        ----------
        path: str, pathlib.Path
        The other parameters are identical to the ones in the AFQMC class.
        """
        return cls._from_staged_common(
            path,
            n_blocks=n_blocks,
            seed=seed,
            dt=dt,
            n_prop_steps=n_prop_steps,
            n_walkers=n_walkers,
            n_chunks=n_chunks,
        )


class AfqmcLnoFrag(Afqmc):
    params_cls = QmcParamsLno

    def __init__(
        self,
        mf_or_cc: Any,
        *,
        frozen_orbitals: ArrayLike | None = None,
        chol_cut: float = 1e-5,
        cache: Union[str, Path] | None = None,
        n_eql_blocks: int | None = None,
        n_blocks: int | None = None,
        seed: int | None = None,
        dt: float | None = None,
        n_walkers: int | None = None,
        n_chunks: int | None = None,
        prjlo: NDArray | None = None,
        error_method: Literal["gamma", "blocking"] | None = None,
    ):
        super().__init__(
            mf_or_cc,
            norb_frozen_core=0,
            chol_cut=chol_cut,
            cache=cache,
            n_eql_blocks=n_eql_blocks,
            n_blocks=n_blocks,
            seed=seed,
            dt=dt,
            n_walkers=n_walkers,
            n_chunks=n_chunks,
            error_method=error_method,
        )

        self.mixed_precision = False
        self.prjlo = prjlo
        self.frozen_orbitals = frozen_orbitals

    def stage(self, *, force: bool = False) -> StagedInputs:
        """
        Compute or load HamInput/TrialInput.
        If cache is set and exists, loads unless overwrite_cache=True.
        """
        key = self._key()
        if self._staged is not None and self._cache_key == key and not force:
            return self._staged

        frozen_orbitals = self.frozen_orbitals
        if frozen_orbitals is None:
            frozen_orbitals = np.zeros((0,), dtype=np.int64)

        ham = staging.build_ham_lno(
            self._obj,
            frozen_orbitals=frozen_orbitals,
            chol_cut=self.chol_cut,
        )

        staged = stage_inputs(
            self._obj,
            frozen_orbitals=frozen_orbitals,
            chol_cut=self.chol_cut,
            cache=self.cache,
            overwrite=self.overwrite_cache if self.cache is not None else False,
            verbose=self.verbose,
            ham=ham,
            trial=None,
        )

        self._staged = staged
        self._cache_key = key
        self._job = None
        return staged

    def _key(self) -> tuple:
        base = super()._key()
        return base + (_frozen_cache_key(self.frozen_orbitals),)

    @classmethod
    def from_staged(
        cls,
        path: Union[str, Path],
        *,
        n_eql_blocks: int | None = None,
        n_blocks: int | None = None,
        seed: int | None = None,
        dt: float | None = None,
        n_walkers: int | None = None,
        n_chunks: int = 1,
        prjlo: NDArray | None = None,
        error_method: Literal["gamma", "blocking"] | None = None,
    ) -> "AfqmcLnoFrag":
        staged = load_staged(path)
        meta = staged.meta
        frozen_orbitals = meta["frozen"]
        if frozen_orbitals is not None and not isinstance(frozen_orbitals, np.ndarray):
            frozen_orbitals = np.asarray(frozen_orbitals, dtype=np.int64)

        af = cls(
            None,
            frozen_orbitals=frozen_orbitals,
            chol_cut=meta["chol_cut"],
            n_eql_blocks=n_eql_blocks,
            n_blocks=n_blocks,
            seed=seed,
            dt=dt,
            n_walkers=n_walkers,
            n_chunks=n_chunks,
            prjlo=prjlo,
            error_method=error_method,
        )
        af._staged = staged
        af.source_kind = meta["source_kind"]
        af._cache_key = af._key()
        return af

    def build_job(
        self,
        *,
        force: bool = False,
        trial_data: Any = None,
        trial_ops: Any = None,
        meas_ops: Any = None,
        prop_ops: Any = None,
        block_fn: Callable[..., Any] | None = None,
        prop_kwargs: dict[str, Any] | None = None,
    ) -> Job:
        """
        Assemble a runnable Job from current settings and staged inputs.
        """
        from .core.system import System
        from .meas.rhf import make_lno_rhf_meas_ops

        if self._job is not None and not force:
            return self._job

        if meas_ops is not None:
            raise ValueError("meas_ops must be None as we overwrite it.")

        staged = self.stage()
        params = self._make_params()
        assert isinstance(params, QmcParamsLno)
        self.params = params

        ham = staged.ham
        walker_kind = ham.basis
        sys = System(norb=int(ham.norb), nelec=ham.nelec, walker_kind=walker_kind)
        meas_ops = make_lno_rhf_meas_ops(sys=sys, params=params)

        job = setup_job(
            staged,
            walker_kind=self.walker_kind,
            mixed_precision=self.mixed_precision,
            params=params,
            trial_data=trial_data,
            trial_ops=trial_ops,
            meas_ops=meas_ops,
            prop_ops=prop_ops,
            block_fn=block_fn,
            prop_kwargs=prop_kwargs,
        )
        self._job = job
        return job

    def kernel(self, **driver_kwargs: Any) -> tuple[NDArray, NDArray]:
        """
        Runs AFQMC, returns (e_tot, e_err), and stores samples.
        """
        print(banner_afqmc())
        job = self.build_job()
        self.dump_flags(job)

        obs = driver_kwargs.get("observable_names", ())
        if "orb_corr" not in obs:
            driver_kwargs["observable_names"] = obs + ("orb_corr",)

        qmc_result = job.kernel(**driver_kwargs)

        if not isinstance(qmc_result, QmcResult):
            raise TypeError(
                f"Unexpected return from Job.kernel(), expected QmcResult but received {type(qmc_result)}."
            )

        orb_corr = np.array(qmc_result.observable_means["orb_corr"].real)
        orb_corr_stderr = np.array(qmc_result.observable_stderrs["orb_corr"])

        self.qmc_result = qmc_result

        return orb_corr, orb_corr_stderr


def run_afqmc_lno_helper(
    mf: Any,
    norb_act=None,
    nelec_act=None,
    mo_coeff=None,
    frozen_orbitals: ArrayLike | None = None,
    chol_cut: float = 1e-5,
    seed: int | None = None,
    dt: float = 0.005,
    n_walkers: int = 5,
    nblocks: int = 1000,
    target_error: float = 1e-4,
    prjlo: NDArray | None = None,
    n_eql: int = 2,
):
    from pyscf import scf

    # choose the orbital basis
    if mo_coeff is None:
        if isinstance(mf, scf.uhf.UHF):
            mo_coeff = mf.mo_coeff[0]
        elif isinstance(mf, scf.rhf.RHF):
            mo_coeff = mf.mo_coeff
        else:
            raise Exception("# Invalid mean field object!")

    mf2 = copy.deepcopy(mf)
    mf2.mo_coeff = mo_coeff

    myafqmc = AfqmcLnoFrag(
        mf2,
        frozen_orbitals=frozen_orbitals,
        chol_cut=chol_cut,
        n_eql_blocks=n_eql,
        n_blocks=nblocks,
        seed=seed,
        dt=dt,
        n_walkers=n_walkers,
        prjlo=prjlo,
    )
    mean_ecorr, err_ecorr = myafqmc.kernel(target_error=target_error)

    return mean_ecorr, err_ecorr


# Backward-compatible aliases
AFQMC = Afqmc
AFQMCFp = AfqmcFp
