from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, ClassVar, Union, cast

import numpy as np
from jax.sharding import Mesh

print = partial(print, flush=True)

from . import driver
from .cisd_workflow import (
    CcModeConfig,
    CisdPairSamplingConfig,
    CisdWorkflowConfig,
    _CcOptions,
)
from .driver import MixedEstimatorQmcResult, QmcResult
from .core.ops import MeasOps, TrialOps
from .core.system import System, WalkerKind
from .ham.chol import HamChol
from .prop.afqmc import make_prop_ops
from .prop.blocks import block as default_block, block_mixed_estimator
from .prop.types import PropOps, PropState, QmcParams, QmcParamsBase
from .runtime_layout import QmcRuntime, RuntimeLayout, make_runtime_layout
from .trial.builders import Estimator, Guide, _guide_bundle, _mode_options, make_estimator
from .trial.builders import make_guide as make_guide
from .staging import StagedInputs, _prepare_stage_modes, _resolve_stage_frozen_arg, load, stage


def _setup_begin(message: str) -> float:
    print(f"[setup] {message}...")
    return time.time()


def _setup_end(start: float, message: str, *, details: str | None = None) -> None:
    suffix = f" | {details}" if details else ""
    print(f"[setup] {message} in {time.time() - start:.2f}s{suffix}")


def _filter_kwargs_for(callable_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """
    Filter kwargs to only those accepted by callable_obj's signature.
    """
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    return {k: v for k, v in kwargs.items() if k in params}


def _make_dataclass_params(
    params_type: type[QmcParamsBase],
    *,
    params: QmcParamsBase | None = None,
    seed: int | None = None,
    **params_kwargs: Any,
) -> QmcParamsBase:
    base = params or params_type()

    if seed is None and params is None:
        seed = int(np.random.randint(0, int(1e9)))

    merged = dict(params_kwargs)
    if seed is not None:
        merged["seed"] = int(seed)

    merged = _filter_kwargs_for(params_type, merged)

    return replace(base, **merged)


def _make_params(
    *,
    params: QmcParams | None = None,
    n_eql_blocks: int | None = None,
    n_blocks: int | None = None,
    seed: int | None = None,
    dt: float | None = None,
    n_walkers: int | None = None,
    **params_kwargs: Any,
) -> QmcParams:
    explicit: dict[str, Any] = {}
    if n_eql_blocks is not None:
        explicit["n_eql_blocks"] = int(n_eql_blocks)
    if n_blocks is not None:
        explicit["n_blocks"] = int(n_blocks)
    if dt is not None:
        explicit["dt"] = float(dt)
    if n_walkers is not None:
        explicit["n_walkers"] = int(n_walkers)
    return cast(
        QmcParams,
        _make_dataclass_params(
            QmcParams,
            params=params,
            seed=seed,
            **params_kwargs,
            **explicit,
        ),
    )


def _make_prop(
    ham_data: HamChol,
    walker_kind: str,
    sys: System | None = None,
    *,
    mixed_precision: bool,
    packed_cholesky: bool | None = None,
) -> Any:
    return make_prop_ops(
        ham_data.basis,
        walker_kind,
        mixed_precision=mixed_precision,
        packed_cholesky=packed_cholesky,
    )


def _resolve_default_walker_kind(ham: Any, walker_kind: WalkerKind | None) -> WalkerKind:
    if walker_kind is None:
        return cast(WalkerKind, ham.basis)
    return walker_kind


@dataclass
class Job:
    """
    A fully assembled AFQMC run bundle.
    """

    staged: StagedInputs
    sys: System
    params: QmcParamsBase
    ham_data: HamChol
    trial_data: object
    trial_ops: TrialOps
    meas_ops: MeasOps
    prop_ops: PropOps
    block_fn: Callable[..., Any]
    runtime_layout: RuntimeLayout
    mesh: Mesh | None = None
    estimator: Estimator | None = None
    guide_kind: str = "custom"
    _runtime_prop_ctx: object | None = field(default=None, init=False, repr=False)
    _runtime_meas_ctx: object | None = field(default=None, init=False, repr=False)
    _runtime_state: PropState | None = field(default=None, init=False, repr=False)

    params_cls: ClassVar[type[QmcParamsBase]] = QmcParams
    driver_fn: ClassVar[Callable[..., Any]] = staticmethod(driver.run_qmc)

    @property
    def guide(self) -> Guide:
        return Guide(self.trial_data, self.trial_ops, self.meas_ops, self.guide_kind, self.sys)

    def _prepare_runtime(
        self,
        *,
        state: PropState | None = None,
        meas_ctx: object | None = None,
        prop_ctx: object | None = None,
    ) -> tuple[PropState, object, object]:
        if prop_ctx is None:
            prop_ctx = self._runtime_prop_ctx
        if meas_ctx is None:
            meas_ctx = self._runtime_meas_ctx
        if state is None:
            state = self._runtime_state

        if prop_ctx is not None and meas_ctx is not None and state is not None:
            return state, meas_ctx, prop_ctx

        prepared = self.runtime_layout.prepare(
            self,
            state=state,
            meas_ctx=meas_ctx,
            prop_ctx=prop_ctx,
        )
        self.ham_data = prepared.ham_data

        self._runtime_prop_ctx = prepared.prop_ctx
        self._runtime_meas_ctx = prepared.meas_ctx
        self._runtime_state = prepared.state
        return prepared.state, prepared.meas_ctx, prepared.prop_ctx

    def prepare_runtime(
        self,
        *,
        state: PropState | None = None,
        meas_ctx: object | None = None,
        prop_ctx: object | None = None,
    ) -> tuple[PropState, QmcRuntime]:
        """Prepare owned inputs for this Job or a low-level mixed/PT driver.

        Pass the returned runtime to the driver; its update hook adopts any
        new Cholesky ordering in this Job's caches as well.
        """
        state, meas_ctx, prop_ctx = self._prepare_runtime(
            state=state,
            meas_ctx=meas_ctx,
            prop_ctx=prop_ctx,
        )
        return state, QmcRuntime(
            self.ham_data,
            prop_ctx,
            meas_ctx,
            on_update=self._adopt_runtime,
        )

    def kernel(self, **driver_kwargs: Any) -> QmcResult | MixedEstimatorQmcResult:
        """
        Run AFQMC energy driver.
        Extra kwargs are forwarded to driver.run_qmc_energy (e.g. state=..., meas_ctx=...).
        """
        assert isinstance(self.params, self.params_cls)
        driver_kwargs.setdefault("mesh", self.mesh)
        if self.params_cls is QmcParams:
            assert isinstance(self.params, QmcParams)
            state, runtime = self.prepare_runtime(
                state=driver_kwargs.pop("state", None),
                meas_ctx=driver_kwargs.pop("meas_ctx", None),
                prop_ctx=driver_kwargs.pop("prop_ctx", None),
            )
            if self.estimator is not None:
                return driver.run_mixed_estimator_qmc(
                    sys=self.sys,
                    params=self.params,
                    state=state,
                    runtime=runtime,
                    guide_data=self.trial_data,
                    guide_ops=self.trial_ops,
                    guide_meas_ops=self.meas_ops,
                    guide_prop_ops=self.prop_ops,
                    estimator_data=self.estimator.data,
                    estimator_ops=self.estimator.ops,
                    mixed_block_fn=self.block_fn,
                    **driver_kwargs,
                )
            driver_kwargs["state"] = state
            return self.driver_fn(
                sys=self.sys,
                params=self.params,
                runtime=runtime,
                trial_ops=self.trial_ops,
                trial_data=self.trial_data,
                meas_ops=self.meas_ops,
                prop_ops=self.prop_ops,
                block_fn=self.block_fn,
                **driver_kwargs,
            )
        state, meas_ctx, prop_ctx = self._prepare_runtime(
            state=driver_kwargs.get("state"),
            meas_ctx=driver_kwargs.get("meas_ctx"),
            prop_ctx=driver_kwargs.get("prop_ctx"),
        )
        driver_kwargs.update(state=state, meas_ctx=meas_ctx, prop_ctx=prop_ctx)
        out = self.driver_fn(
            sys=self.sys,
            params=self.params,
            ham_data=self.ham_data,
            trial_ops=self.trial_ops,
            trial_data=self.trial_data,
            meas_ops=self.meas_ops,
            prop_ops=self.prop_ops,
            block_fn=self.block_fn,
            **driver_kwargs,
        )
        return out

    def _adopt_runtime(self, runtime: QmcRuntime) -> None:
        self.ham_data = runtime.ham_data
        self._runtime_prop_ctx = runtime.prop_ctx
        self._runtime_meas_ctx = runtime.meas_ctx


def _assemble_job(
    obj_or_staged: Union[Any, StagedInputs, str, Path],
    *,
    norb_frozen_core: int | None = None,
    norb_frozen: int | None = None,
    chol_cut: float = 1e-5,
    cache: Union[str, Path] | None = None,
    overwrite: bool = False,
    verbose: bool = False,
    walker_kind: WalkerKind | None = None,
    mesh: Mesh | None = None,
    mixed_precision: bool = True,
    params: QmcParamsBase | None = None,
    trial_data: Any = None,
    trial_ops: Any = None,
    meas_ops: Any = None,
    prop_ops: Any = None,
    block_fn: Callable[..., Any] | None = None,
    params_kwargs: dict[str, Any] | None = None,
    prop_kwargs: dict[str, Any] | None = None,
    cisd_workflow: CisdWorkflowConfig | None = None,
    guide: str | Guide | None = None,
    estimator: str | Estimator | None = None,
    measure_guide_energy: bool | None = None,
    guide_modes: CcModeConfig | None = None,
    estimator_modes: CcModeConfig | None = None,
    compression: float | None = None,
    pair_sampling: bool | None = None,
    params_builder: Callable[..., QmcParamsBase],
    prop_builder: Callable[..., Any],
    default_block_fn: Callable[..., Any],
    job_cls: type[Job],
    walker_kind_resolver: Callable[[Any, WalkerKind | None], WalkerKind],
) -> Job:
    trial_data_override = trial_data
    trial_ops_override = trial_ops
    meas_ops_override = meas_ops
    prop_ops_override = prop_ops

    resolved_norb_frozen_core = cast(
        int | None,
        _resolve_stage_frozen_arg(norb_frozen_core, norb_frozen, None),
    )

    manual_guide = any(value is not None for value in (trial_data, trial_ops, meas_ops))
    if manual_guide and (guide is not None or cisd_workflow is not None or guide_modes is not None):
        raise ValueError(
            "A guide or cisd_workflow cannot be combined with trial_data, trial_ops, or meas_ops overrides."
        )
    default_projection = not manual_guide and job_cls is Job and block_fn is None
    selections = _mode_options(
        "custom" if manual_guide or job_cls is not Job else guide,
        estimator if default_projection or estimator is not None else "guide",
        guide_modes,
        estimator_modes,
        cisd_workflow,
        compression,
        pair_sampling,
    )
    if isinstance(obj_or_staged, StagedInputs):
        staged = _prepare_stage_modes(obj_or_staged, **selections, verbose=verbose, persist=False)
    elif isinstance(obj_or_staged, (str, Path)):
        staged = load(obj_or_staged, **selections)
    else:
        staged = stage(
            obj_or_staged,
            norb_frozen_core=resolved_norb_frozen_core,
            chol_cut=chol_cut,
            cache=cache,
            overwrite=overwrite,
            verbose=verbose,
            **selections,
        )
    ham = staged.ham
    options = _CcOptions.resolve(staged.meta.get("cc_options"), **selections)
    roles = options.selections(selections["guide"], selections["estimator"])
    guide_modes, estimator_modes = roles["guide_modes"], roles["estimator_modes"]
    resolved_walker_kind = walker_kind_resolver(ham, walker_kind)
    sys = System(norb=int(ham.norb), nelec=ham.nelec, walker_kind=resolved_walker_kind)

    qmc_params = params_builder(params=params, **(params_kwargs or {}))

    # Resolve the projected bra against the CC source before selecting a different guide.
    source = staged
    resolved_estimator = estimator
    if resolved_estimator is None:
        cc_default = (
            selections["estimator"] == "ptccsd"
            and staged.trial.kind in ("cisd", "ucisd")
            and staged.trial.source_kind == "cc"
            and staged.meta.get("ccpy_order", 2) == 2
            and sys.walker_kind != "generalized"
        )
        resolved_estimator = "ptccsd" if cc_default else "guide"

    same_cisd = (
        resolved_estimator == "cisd"
        and guide in (None, "cisd", "ucisd", "gcisd")
        and staged.trial.kind in ("cisd", "ucisd", "gcisd")
        and not manual_guide
        and estimator_modes == guide_modes
    )
    projected = None
    if isinstance(resolved_estimator, Estimator):
        projected = resolved_estimator
    elif resolved_estimator != "guide" and not same_cisd:
        projected = make_estimator(
            source,
            resolved_estimator,
            modes=estimator_modes,
            compression=0.0,
            pair_sampling=options.sample,
            walker_kind=sys.walker_kind,
            mixed_precision=mixed_precision,
        )
    if projected is not None and measure_guide_energy is not None:
        ops = replace(projected.ops, use_for_population_control=not measure_guide_energy)
        projected = replace(projected, ops=ops)

    workflow = cisd_workflow
    if guide_modes is not None:
        workflow = workflow or CisdWorkflowConfig(modes=guide_modes)
        if projected is not None and projected.ops.use_for_population_control:
            workflow = replace(workflow, pair_sampling=None)
        elif options.compression is not None or options.pair_sampling is not None:
            sampling = None
            if options.sample:
                sampling = workflow.pair_sampling or CisdPairSamplingConfig()
            workflow = replace(workflow, pair_sampling=sampling)

    if isinstance(guide, Guide):
        guide_bundle = guide
    elif not all(value is not None for value in (trial_data, trial_ops, meas_ops)):
        guide_bundle, staged = _guide_bundle(
            staged,
            sys,
            guide,
            mixed_precision,
            workflow,
            overrides=(trial_data, trial_ops, meas_ops) if manual_guide else None,
        )
    else:
        guide_bundle = Guide(trial_data, trial_ops, meas_ops)
    trial_data = guide_bundle.data if trial_data is None else trial_data
    trial_ops = guide_bundle.trial_ops if trial_ops is None else trial_ops
    meas_ops = guide_bundle.meas_ops if meas_ops is None else meas_ops

    for role in (guide_bundle, projected):
        if role is not None and role.system is not None and role.system != sys:
            raise ValueError(f"Prepared {role.kind} uses {role.system}, but this job uses {sys}.")

    if isinstance(guide, Guide) or workflow is not None:
        trial_data_override = trial_data
        trial_ops_override = trial_ops
        meas_ops_override = meas_ops

    runtime_layout = make_runtime_layout(
        staged=staged,
        allow_host_rhf=job_cls is Job,
        keep_full_chol=projected is not None,
        trial_data_override=trial_data_override,
        trial_ops_override=trial_ops_override,
        meas_ops_override=meas_ops_override,
        prop_ops_override=prop_ops_override,
        mixed_precision=mixed_precision,
        packed_cholesky=(prop_kwargs or {}).get("packed_cholesky"),
    )
    t_ham_runtime = _setup_begin("preparing runtime Hamiltonian")
    ham_data = runtime_layout.make_initial_ham_data(ham, mesh)
    _setup_end(t_ham_runtime, "runtime Hamiltonian ready")

    if prop_ops is None:
        prop_ops = prop_builder(
            ham_data,
            sys.walker_kind,
            sys=sys,
            mixed_precision=mixed_precision,
            **(prop_kwargs or {}),
        )

    if block_fn is None:
        block_fn = block_mixed_estimator if projected is not None else default_block_fn

    return job_cls(
        staged=staged if workflow is not None else source,
        sys=sys,
        params=qmc_params,
        ham_data=ham_data,
        trial_data=trial_data,
        trial_ops=trial_ops,
        meas_ops=meas_ops,
        prop_ops=prop_ops,
        block_fn=block_fn,
        runtime_layout=runtime_layout,
        mesh=mesh,
        estimator=projected,
        guide_kind=guide_bundle.kind,
    )


def setup(
    obj_or_staged: Union[Any, StagedInputs, str, Path],
    *,
    # staging options (used only if we need to stage)
    norb_frozen_core: int | None = None,
    norb_frozen: int | None = None,
    chol_cut: float = 1e-5,
    cache: Union[str, Path] | None = None,
    overwrite: bool = False,
    verbose: bool = False,
    # system/prop options
    walker_kind: WalkerKind | None = None,
    mesh: Mesh | None = None,
    mixed_precision: bool = True,
    cisd_workflow: CisdWorkflowConfig | None = None,
    guide: str | Guide | None = None,
    estimator: str | Estimator | None = None,
    measure_guide_energy: bool | None = None,
    guide_modes: CcModeConfig | None = None,
    estimator_modes: CcModeConfig | None = None,
    compression: float | None = None,
    pair_sampling: bool | None = None,
    # params options
    params: QmcParams | None = None,
    # overrides for customized runs
    trial_data: Any = None,
    trial_ops: Any = None,
    meas_ops: Any = None,
    prop_ops: Any = None,
    block_fn: Callable[..., Any] | None = None,
    # extra kwargs
    params_kwargs: dict[str, Any] | None = None,
    prop_kwargs: dict[str, Any] | None = None,
) -> Job:
    """
    Assemble a runnable AFQMC Job from either:
      - a pyscf mf/cc object,
      - StagedInputs,
      - or a path to a staged .h5 cache file.

    Basic usage:
        job = setup(mf)
        job.kernel()

    CCSD/UCCSD defaults to a CISD guide and a PT-CCSD projected energy.
    Use guide="hf" or estimator="cisd" to change either role, or supply
    objects from make_guide() and make_estimator(). estimator="guide" uses
    the selected guide's local energy. Set measure_guide_energy=True to measure
    both energies and control the shift with the guide.

    For the compressed, pair-sampled CC workflow use setup(mycc, compression=0.01).
    Set pair_sampling=False to measure deterministically with the same modes.

    Real FP32 VHS Choleskies are packed by default, assuming symmetric factors.
    Set prop_kwargs={"packed_cholesky": False} to retain full VHS storage.

    Advanced usage:
        staged = stage(cc, cache="afqmc.h5")
        job = setup(staged, walker_kind="restricted", mixed_precision=False, params=myparams)
        job.kernel()

    Retained-mode CISD/UCISD usage:
        workflow = CisdWorkflowConfig.pair_sampled(discarded_norm_target=0.1)
        job = setup("afqmc.h5", walker_kind="restricted", cisd_workflow=workflow)
        job.kernel(target_error=2.0e-4)
    """
    return _assemble_job(
        obj_or_staged,
        norb_frozen_core=norb_frozen_core,
        norb_frozen=norb_frozen,
        chol_cut=chol_cut,
        cache=cache,
        overwrite=overwrite,
        verbose=verbose,
        walker_kind=walker_kind,
        mesh=mesh,
        mixed_precision=mixed_precision,
        cisd_workflow=cisd_workflow,
        guide=guide,
        estimator=estimator,
        measure_guide_energy=measure_guide_energy,
        guide_modes=guide_modes,
        estimator_modes=estimator_modes,
        compression=compression,
        pair_sampling=pair_sampling,
        params=params,
        trial_data=trial_data,
        trial_ops=trial_ops,
        meas_ops=meas_ops,
        prop_ops=prop_ops,
        block_fn=block_fn,
        params_kwargs=params_kwargs,
        prop_kwargs=prop_kwargs,
        params_builder=_make_params,
        prop_builder=_make_prop,
        default_block_fn=default_block,
        job_cls=Job,
        walker_kind_resolver=_resolve_default_walker_kind,
    )
