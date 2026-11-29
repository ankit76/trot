from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping, TypedDict, Union, cast

import h5py
import numpy as np

from .core.system import System
from .cc_amplitudes import connected_amplitudes
from .staging import StagedInputs, TrialInput, dump, load_trial

ModeSolver = Literal["auto", "dense", "lanczos"]


@dataclass(frozen=True)
class CcModeConfig:
    """Host-side mode selection for CI coefficients or connected CC amplitudes.

    A zero threshold or zero discarded-norm target requests the exact,
    full-rank mode representation.  A nonzero selection changes the trial
    wave function and is therefore always explicit.
    """

    threshold: float | None = None
    discarded_norm_target: float | None = None
    minimum_rank: int = 0
    solver: ModeSolver = "auto"
    dense_max_dim: int | None = None
    lanczos_initial_rank: int = 256
    lanczos_tol: float = 1.0e-9
    lanczos_maxiter: int | None = None

    def __post_init__(self) -> None:
        if self.threshold is None and self.discarded_norm_target is None:
            object.__setattr__(self, "discarded_norm_target", 0.0)
        if self.threshold is not None and self.threshold < 0.0:
            raise ValueError("CISD mode threshold must be nonnegative.")
        if self.discarded_norm_target is not None and not (0.0 <= self.discarded_norm_target < 1.0):
            raise ValueError("discarded_norm_target must lie in [0, 1).")
        if self.minimum_rank < 0:
            raise ValueError("minimum_rank must be nonnegative.")
        if self.solver not in ("auto", "dense", "lanczos"):
            raise ValueError("solver must be 'auto', 'dense', or 'lanczos'.")
        if self.dense_max_dim is not None and self.dense_max_dim <= 0:
            raise ValueError("dense_max_dim must be positive when provided.")
        if self.lanczos_initial_rank <= 0:
            raise ValueError("lanczos_initial_rank must be positive.")
        if self.lanczos_tol <= 0.0:
            raise ValueError("lanczos_tol must be positive.")
        if self.lanczos_maxiter is not None and self.lanczos_maxiter <= 0:
            raise ValueError("lanczos_maxiter must be positive when provided.")

    def cache_key(self, trial_kind: str, method: str = "cisd") -> str:
        kind = trial_kind.lower()
        if kind not in {"cisd", "ucisd"}:
            raise ValueError(
                f"Mode compression requires staged trial kind cisd or ucisd, received {trial_kind!r}."
            )
        if method == "ptccsd":
            kind = "ptccsd" if kind == "cisd" else "ptuccsd"
        elif method != "cisd":
            raise ValueError(f"Mode compression is available for cisd and ptccsd, got {method!r}.")
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(f"{kind}:{payload}".encode()).hexdigest()[:16]
        return f"{kind}_modes_{digest}"


CisdModeConfig = CcModeConfig  # Original CISD workflow API.


class _ModeSelections(TypedDict):
    guide: str | None
    estimator: str
    guide_modes: CcModeConfig | None
    estimator_modes: CcModeConfig | None


class _ModeRequests(_ModeSelections):
    compression: float | None
    pair_sampling: bool | None


@dataclass(frozen=True)
class _CcOptions:
    """Run defaults explicitly chosen when staging a CC source."""

    compression: float | None = None
    pair_sampling: bool | None = None
    guide_modes: CcModeConfig | None = None
    estimator_modes: CcModeConfig | None = None

    @classmethod
    def resolve(
        cls,
        saved,
        *,
        guide=None,
        estimator="ptccsd",
        compression=None,
        pair_sampling=None,
        guide_modes=None,
        estimator_modes=None,
    ):
        if guide_modes is not None and guide not in (None, "cisd", "ucisd"):
            raise ValueError("guide_modes requires a named CISD guide.")
        if estimator_modes is not None and estimator not in ("cisd", "ptccsd"):
            raise ValueError("estimator_modes requires a named cisd or ptccsd estimator.")
        saved = saved or {}
        if compression is None:
            compression = saved.get("compression")
            if guide_modes is None and saved.get("guide_modes") is not None:
                guide_modes = CcModeConfig(**saved["guide_modes"])
            if estimator_modes is None and saved.get("estimator_modes") is not None:
                estimator_modes = CcModeConfig(**saved["estimator_modes"])
        if compression is not None:
            if (
                not isinstance(compression, (float, int, np.floating, np.integer))
                or isinstance(compression, (bool, np.bool_))
                or not 0 <= compression < 1
            ):
                raise ValueError("compression must be a discarded-norm tolerance in [0, 1).")
            compression = float(compression)
        if pair_sampling is None:
            pair_sampling = saved.get("pair_sampling")
        if pair_sampling is not None:
            if not isinstance(pair_sampling, (bool, np.bool_)):
                raise TypeError("pair_sampling must be True, False, or None.")
            pair_sampling = bool(pair_sampling)
        return cls(compression, pair_sampling, guide_modes, estimator_modes)

    @property
    def sample(self) -> bool:
        return self.pair_sampling if self.pair_sampling is not None else bool(self.compression)

    def selections(self, guide: str | None, estimator: str) -> _ModeSelections:
        common = None
        if self.compression or self.sample:
            common = CcModeConfig(discarded_norm_target=self.compression or 0.0)
        return _ModeSelections(
            guide=guide,
            guide_modes=(self.guide_modes or common) if guide in (None, "cisd", "ucisd") else None,
            estimator=estimator,
            estimator_modes=(
                (self.estimator_modes or common) if estimator in ("ptccsd", "cisd") else None
            ),
        )

    def metadata(self):
        if self.compression is None and self.pair_sampling is None:
            return None
        return _jsonable_metadata({k: v for k, v in asdict(self).items() if v is not None})


@dataclass(frozen=True)
class CisdPairSamplingConfig:
    """Automatic walker--Cholesky pair-sampling policy.

    The detailed proposal and batching choices intentionally live here rather
    than as flat :class:`Afqmc` flags. After equilibration, the tail-noise limit
    is ``target_tail_std_fraction`` times the standard deviation of the exact
    calibration-population energies. ``kernel(target_error=...)`` controls
    stopping independently. ``final_error_sampling_fraction`` is retained for
    input compatibility but no longer affects tuning.
    """

    initial_head_fraction: float = 0.125
    initial_pair_sample_size: int = 4096
    final_error_sampling_fraction: float = 0.2
    target_tail_std_fraction: float = 0.35
    safety_factor: float = 1.0
    cross_validation_quantile: float = 1.0
    guide_chol_batch_size: int = 16
    head_chol_batch_size: int = 16
    tuning_n_chunks: int = 10
    tuning_chol_batch_size: int = 16
    tuning_population_count: int = 5
    tuning_population_spacing_blocks: int = 2
    production_initial_n_chunks: int = 1
    tail_probability_uniform_mix: float = 0.01
    walker_guide_weight_mix: float = 0.1
    settling_blocks: int = 5

    def __post_init__(self) -> None:
        if not 0.0 <= self.initial_head_fraction < 1.0:
            raise ValueError("initial_head_fraction must lie in [0, 1).")
        if self.initial_pair_sample_size < 2:
            raise ValueError(
                "initial_pair_sample_size must be at least two for half-sample diagnostics."
            )
        if not 0.0 < self.final_error_sampling_fraction <= 1.0:
            raise ValueError("final_error_sampling_fraction must lie in (0, 1].")
        if self.target_tail_std_fraction <= 0.0:
            raise ValueError("target_tail_std_fraction must be positive.")
        if self.safety_factor <= 0.0:
            raise ValueError("safety_factor must be positive.")
        if not 0.0 < self.cross_validation_quantile <= 1.0:
            raise ValueError("cross_validation_quantile must lie in (0, 1].")
        for name in (
            "guide_chol_batch_size",
            "head_chol_batch_size",
            "tuning_n_chunks",
            "tuning_chol_batch_size",
            "tuning_population_count",
            "production_initial_n_chunks",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.tuning_population_spacing_blocks <= 0:
            raise ValueError("tuning_population_spacing_blocks must be positive.")
        if not 0.0 <= self.tail_probability_uniform_mix <= 1.0:
            raise ValueError("tail_probability_uniform_mix must lie in [0, 1].")
        if not 0.0 < self.walker_guide_weight_mix <= 1.0:
            raise ValueError("walker_guide_weight_mix must lie in (0, 1].")
        if self.settling_blocks < 0:
            raise ValueError("settling_blocks must be nonnegative.")


@dataclass(frozen=True)
class CisdWorkflowConfig:
    """Opt-in retained-mode and energy-sampling workflow for CISD trials."""

    modes: CisdModeConfig = CisdModeConfig()
    pair_sampling: CisdPairSamplingConfig | None = None
    n_mode_chunks: int = 1
    memory_mode: Literal["high"] = "high"

    def __post_init__(self) -> None:
        if self.n_mode_chunks <= 0:
            raise ValueError("n_mode_chunks must be positive.")
        if self.memory_mode != "high":
            raise ValueError("retained-mode CISD workflows currently require memory_mode='high'.")

    @classmethod
    def pair_sampled(
        cls,
        *,
        discarded_norm_target: float = 0.0,
        solver: ModeSolver = "auto",
        n_mode_chunks: int = 1,
    ) -> CisdWorkflowConfig:
        return cls(
            modes=CisdModeConfig(
                threshold=None,
                discarded_norm_target=discarded_norm_target,
                solver=solver,
            ),
            pair_sampling=CisdPairSamplingConfig(),
            n_mode_chunks=n_mode_chunks,
        )


@dataclass(frozen=True)
class PreparedCisdModes:
    trial_kind: Literal["cisd", "ucisd"]
    cache_key: str
    data: Mapping[str, np.ndarray]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class CisdRuntimeBundle:
    staged: StagedInputs
    trial_data: Any
    trial_ops: Any
    meas_ops: Any


def _jsonable_metadata(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable_metadata(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable_metadata(item) for item in value]
    return value


def _prepare_from_trial(
    trial: TrialInput,
    config: CisdModeConfig,
    *,
    method: str = "cisd",
    verbose: bool,
) -> PreparedCisdModes:
    kind = trial.kind.lower()
    if kind not in ("cisd", "ucisd"):
        raise ValueError(
            f"Mode preparation requires staged trial kind 'cisd' or 'ucisd', got {kind!r}."
        )
    cache_key = config.cache_key(kind, method)
    started = time.perf_counter()
    connected = method == "ptccsd"
    raw = connected_amplitudes(trial) if connected else trial.data
    prefix = "t" if connected else "ci"
    options = dict(asdict(config), verbose=verbose)
    if kind == "cisd":
        from .trial.cisd_modes import factorize_cisd_k_modes

        singles = raw[prefix + "1"]
        factorization = factorize_cisd_k_modes(raw[prefix + "2"], **options)
        data = {
            prefix + "1": np.asarray(singles),
            "nocc_t_core": np.asarray(raw.get("nocc_t_core", 0), dtype=np.int64),
            "nvir_t_outer": np.asarray(raw.get("nvir_t_outer", 0), dtype=np.int64),
        }
        metadata: dict[str, Any] = {"pair_dimension": int(np.size(singles))}
        representation = "ptccsd_modes" if connected else "cisd_modes"
    else:
        from .trial.ucisd_modes import factorize_ucisd_k_modes

        factorization = factorize_ucisd_k_modes(
            *(raw[prefix + "2" + block] for block in ("aa", "ab", "bb")), **options
        )
        data = {key: np.asarray(raw[key]) for key in ("mo_coeff_a", "mo_coeff_b")}
        for spin in ("a", "b"):
            data[("t1" if connected else "c1") + spin] = np.asarray(raw[prefix + "1" + spin])
        metadata = {
            "pair_dimensions": list(factorization.pair_dims),
            "combined_pair_dimension": factorization.combined_dim,
        }
        representation = "ptuccsd_modes" if connected else "ucisd_modes"
    data.update(
        eigenvalues=np.asarray(factorization.eigenvalues), modes=np.asarray(factorization.modes)
    )
    metadata.update(
        trial_kind=kind,
        representation=representation,
        mode_rank=factorization.rank,
        natural_mode_rank=factorization.natural_rank,
        solver=factorization.solver,
        dense_driver=factorization.dense_driver,
        threshold=factorization.threshold,
        discarded_norm_target=factorization.discarded_norm_target,
        discarded_norm_fraction=factorization.discarded_norm_fraction,
    )
    metadata.update(
        {
            "cache_key": cache_key,
            "configuration": asdict(config),
            "factorization_seconds": time.perf_counter() - started,
            "storage_bytes": int(sum(array.nbytes for array in data.values())),
            "representation_format_version": 1,
        }
    )
    return PreparedCisdModes(
        trial_kind=kind,
        cache_key=cache_key,
        data=data,
        metadata=_jsonable_metadata(metadata),
    )


def _derived_group_path(cache_key: str) -> str:
    return f"trial/derived/{cache_key}"


def _h5_string(value: Any) -> str:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def has_cached_cisd_modes(path: Union[str, Path], config: CisdModeConfig) -> bool:
    cache_path = Path(path).expanduser().resolve()
    if not cache_path.exists():
        return False
    with h5py.File(cache_path, "r") as handle:
        if "trial" not in handle:
            return False
        kind = _h5_string(handle["trial"].attrs["kind"])
        return _derived_group_path(config.cache_key(kind)) in handle


def load_cached_cisd_modes(
    path: Union[str, Path],
    config: CisdModeConfig,
    *,
    method: str = "cisd",
) -> PreparedCisdModes | None:
    cache_path = Path(path).expanduser().resolve()
    if not cache_path.exists():
        return None
    with h5py.File(cache_path, "r") as handle:
        if "trial" not in handle:
            return None
        kind = _h5_string(handle["trial"].attrs["kind"]).lower()
        key = config.cache_key(kind, method)
        group_path = _derived_group_path(key)
        if group_path not in handle:
            return None
        group = cast(h5py.Group, handle[group_path])
        metadata = json.loads(_h5_string(group.attrs["metadata_json"]))
        data_group = cast(h5py.Group, group["data"])
        data = {name: np.asarray(data_group[name]) for name in data_group.keys()}
    return PreparedCisdModes(
        trial_kind=kind,  # type: ignore[arg-type]
        cache_key=key,
        data=data,
        metadata=metadata,
    )


def _write_mode_group(group: h5py.Group, prepared: PreparedCisdModes) -> None:
    group.attrs["metadata_json"] = json.dumps(
        prepared.metadata, sort_keys=True, separators=(",", ":")
    )
    data_group = group.create_group("data")
    for name, value in prepared.data.items():
        data_group.create_dataset(name, data=np.asarray(value))


def _store_prepared_modes(
    path: Path,
    prepared: PreparedCisdModes,
    *,
    overwrite: bool,
) -> None:
    if not overwrite:
        with h5py.File(path, "r") as handle:
            if _derived_group_path(prepared.cache_key) in handle:
                return
    temporary_name = f"__tmp_{prepared.cache_key}_{uuid.uuid4().hex}"
    with h5py.File(path, "r+") as handle:
        trial_group = cast(h5py.Group, handle["trial"])
        stored_kind = _h5_string(trial_group.attrs["kind"]).lower()
        if stored_kind != prepared.trial_kind:
            raise ValueError(
                f"cannot store {prepared.trial_kind} modes in a {stored_kind} trial cache."
            )
        derived = trial_group.require_group("derived")
        if prepared.cache_key in derived:
            if not overwrite:
                return
        temporary = derived.create_group(temporary_name)
        _write_mode_group(temporary, prepared)
        handle.flush()
        if prepared.cache_key in derived:
            del derived[prepared.cache_key]
        derived.move(temporary_name, prepared.cache_key)
        handle.flush()


def _prepare_selections(
    source, selections, *, cache=None, persist=False, overwrite=False, verbose=False
):
    if not isinstance(source, StagedInputs):
        staged = None
        path = Path(source).expanduser().resolve()
        if cache is not None and Path(cache).expanduser().resolve() != path:
            raise ValueError("cache must match the source archive.")
    else:
        staged = source
        path = staged.source_path if cache is None else Path(cache).expanduser().resolve()
        if persist and path is not None and not path.exists():
            dump(staged, path)

    prepared = {}
    raw = None
    for method, config in selections:
        if config is None or (method, config) in prepared:
            continue
        modes = None
        if staged is not None and not overwrite:
            key = config.cache_key(staged.trial.kind, method)
            modes = staged.prepared_modes.get(key)
            meta = staged.meta.get("trial_representation", {})
            if modes is None and "modes" in staged.trial.data and meta.get("cache_key") == key:
                kind = staged.trial.kind
                if kind not in ("cisd", "ucisd"):
                    raise ValueError(f"Unsupported cached mode trial {kind!r}.")
                modes = PreparedCisdModes(kind, key, staged.trial.data, meta)
        if modes is not None and not persist:
            prepared[method, config] = modes
            continue
        if modes is None and path is not None and not overwrite:
            cached = load_cached_cisd_modes(path, config, method=method)
            if cached is not None:
                prepared[method, config] = cached
                continue
        if modes is None:
            if raw is None:
                if staged is None:
                    assert path is not None
                    raw = load_trial(path)
                else:
                    raw = staged.raw_trial()
            modes = _prepare_from_trial(raw, config, method=method, verbose=verbose)
        if persist and path is not None:
            _store_prepared_modes(path, modes, overwrite=overwrite)
        prepared[method, config] = modes
    return prepared


def prepare_cc_modes(
    staged_or_path: StagedInputs | str | Path,
    config: CcModeConfig,
    *,
    method: str = "cisd",
    cache: str | Path | None = None,
    overwrite: bool = False,
    verbose: bool = True,
) -> PreparedCisdModes:
    """Prepare a CISD or PT-CCSD representation and append it to the source archive, if any."""
    selection = (method, config)
    return _prepare_selections(
        staged_or_path,
        [selection],
        cache=cache,
        persist=True,
        overwrite=overwrite,
        verbose=verbose,
    )[selection]


def prepare_cisd_modes(staged_or_path, config, *, cache=None, overwrite=False, verbose=True):
    """Prepare the CISD guide representation in an existing or new stage archive."""
    return prepare_cc_modes(
        staged_or_path, config, cache=cache, overwrite=overwrite, verbose=verbose
    )


def selected_modes(
    source, guide_modes, estimator_modes, estimator, *, guide=None, persist=True, verbose=False
):
    if guide_modes is not None and guide not in (None, "cisd", "ucisd"):
        raise ValueError("Guide mode compression requires a CISD guide.")
    return _prepare_selections(
        source,
        [("cisd", guide_modes), (estimator, estimator_modes)],
        persist=persist,
        verbose=verbose,
    )


def cached_representation_key(
    path: Union[str, Path],
    workflow: CisdWorkflowConfig | None,
) -> str | None:
    if workflow is None or not has_cached_cisd_modes(path, workflow.modes):
        return None
    cache_path = Path(path).expanduser().resolve()
    with h5py.File(cache_path, "r") as handle:
        kind = _h5_string(handle["trial"].attrs["kind"])
    return workflow.modes.cache_key(kind)


def _make_pair_sampling_configs(
    *,
    trial_kind: str,
    n_chol: int | None,
    config: CisdPairSamplingConfig | None,
) -> tuple[Any | None, Any | None]:
    if config is None or (n_chol is not None and n_chol <= 1):
        return None, None

    common: dict[str, Any] = dict(
        tail_probability_uniform_mix=config.tail_probability_uniform_mix,
        track_half_sample_diagnostic=True,
        walker_guide_policy="head_rms",
        walker_guide_weight_mix=config.walker_guide_weight_mix,
    )
    if trial_kind in ("cisd", "ucisd"):
        common["guard_head_deviations"] = True
    if trial_kind == "cisd":
        from .meas.cisd_modes import (
            CisdModePairSamplingCfg as Sampling,
            CisdModePairTuningCfg as Tuning,
        )
    elif trial_kind == "ucisd":
        from .meas.ucisd_modes import (
            UcisdModePairSamplingCfg as Sampling,
            UcisdModePairTuningCfg as Tuning,
        )
    elif trial_kind == "ptccsd":
        from .meas.ptccsd_modes import (
            PtccsdModePairSamplingCfg as Sampling,
            PtccsdModePairTuningCfg as Tuning,
        )
    elif trial_kind == "ptuccsd":
        from .meas.ptuccsd_modes import (
            PtuccsdModePairSamplingCfg as Sampling,
            PtuccsdModePairTuningCfg as Tuning,
        )
    else:
        raise ValueError(f"Unsupported pair-sampling trial kind {trial_kind!r}.")

    def initial_sampling(n: int):
        head = min(n - 1, round(config.initial_head_fraction * n)) if n > 1 else n
        return Sampling(
            chol_head_size=head,
            pair_sample_size=config.initial_pair_sample_size,
            rank_head_by_guide=True,
            guide_chol_batch_size=config.guide_chol_batch_size,
            head_chol_batch_size=config.head_chol_batch_size,
            **common,
        )

    # Standalone PySCF roles do not need a Hamiltonian until the context is built.
    sampling = initial_sampling if n_chol is None else initial_sampling(n_chol)
    tuning = Tuning(
        guide_policy="population_rms",
        final_error_target_ha=None,
        final_error_sampling_fraction=config.final_error_sampling_fraction,
        target_tail_std_fraction=config.target_tail_std_fraction,
        safety_factor=config.safety_factor,
        cross_validation_quantile=config.cross_validation_quantile,
        tuning_n_chunks=config.tuning_n_chunks,
        tuning_chol_batch_size=config.tuning_chol_batch_size,
        tuning_population_count=config.tuning_population_count,
        tuning_population_spacing_blocks=config.tuning_population_spacing_blocks,
        production_initial_n_chunks=config.production_initial_n_chunks,
        production_head_chol_batch_size=config.head_chol_batch_size,
        settling_blocks=config.settling_blocks,
        **common,
    )
    return sampling, tuning


def make_cisd_runtime_bundle(
    sys: System,
    staged: StagedInputs,
    *,
    mixed_precision: bool,
    workflow: CisdWorkflowConfig,
) -> CisdRuntimeBundle:
    """Resolve retained modes and measurement policy during job assembly."""

    kind = staged.trial.kind.lower()
    if kind not in ("cisd", "ucisd"):
        raise ValueError(
            f"CisdWorkflowConfig requires staged trial kind 'cisd' or 'ucisd', got {kind!r}."
        )
    key = workflow.modes.cache_key(kind)
    prepared = staged.prepared_modes.get(key)
    if prepared is None:
        prepared = prepare_cc_modes(staged, workflow.modes)
    trial_data, trial_ops, meas_ops = _cisd_mode_ops(
        sys,
        prepared,
        workflow,
        mixed_precision,
        n_chol=staged.ham.chol.shape[0],
    )
    runtime_meta = dict(staged.meta)
    runtime_meta["trial_representation"] = prepared.metadata
    runtime_meta["cisd_workflow"] = _jsonable_metadata(asdict(workflow))
    runtime_staged = replace(
        staged,
        trial=replace(staged.trial, data=prepared.data),
        original_trial=staged.raw_trial() if staged.source_path is None else None,
        prepared_modes={**staged.prepared_modes, prepared.cache_key: prepared},
        meta=runtime_meta,
    )
    return CisdRuntimeBundle(
        staged=runtime_staged,
        trial_data=trial_data,
        trial_ops=trial_ops,
        meas_ops=meas_ops,
    )


def _cisd_mode_ops(sys, prepared, workflow, mixed_precision, *, n_chol=None):
    kind, prepared_data = prepared.trial_kind, prepared.data
    energy_sampling, energy_tuning = None, None
    if workflow.pair_sampling is not None:
        energy_sampling, energy_tuning = _make_pair_sampling_configs(
            trial_kind=kind,
            n_chol=n_chol,
            config=workflow.pair_sampling,
        )
    if kind == "cisd":
        from .meas.cisd_modes import make_cisd_mode_meas_ops
        from .trial.cisd_modes import make_cisd_mode_trial_data, make_cisd_mode_trial_ops

        trial_data = make_cisd_mode_trial_data(
            prepared_data,
            sys,
            mixed_precision=mixed_precision,
        )
        trial_ops = make_cisd_mode_trial_ops(sys)
        meas_ops = make_cisd_mode_meas_ops(
            sys,
            mixed_precision=mixed_precision,
            n_mode_chunks=workflow.n_mode_chunks,
            energy_sampling=energy_sampling,
            energy_tuning=energy_tuning,
        )
    elif kind == "ucisd":
        from .meas.ucisd_modes import make_ucisd_mode_meas_ops
        from .trial.ucisd_modes import (
            make_ucisd_mode_trial_data,
            make_ucisd_mode_trial_ops,
        )

        trial_data = make_ucisd_mode_trial_data(
            prepared_data,
            sys,
            mixed_precision=mixed_precision,
        )
        trial_ops = make_ucisd_mode_trial_ops(sys)
        meas_ops = make_ucisd_mode_meas_ops(
            sys,
            memory_mode=workflow.memory_mode,
            mixed_precision=mixed_precision,
            n_mode_chunks=workflow.n_mode_chunks,
            energy_sampling=energy_sampling,
            energy_tuning=energy_tuning,
        )
    else:
        raise ValueError(
            f"CisdWorkflowConfig requires staged trial kind 'cisd' or 'ucisd'; received {kind!r}."
        )

    return trial_data, trial_ops, meas_ops


__all__ = [
    "CcModeConfig",
    "CisdModeConfig",
    "CisdPairSamplingConfig",
    "CisdRuntimeBundle",
    "CisdWorkflowConfig",
    "PreparedCisdModes",
    "cached_representation_key",
    "has_cached_cisd_modes",
    "load_cached_cisd_modes",
    "make_cisd_runtime_bundle",
    "prepare_cc_modes",
    "prepare_cisd_modes",
]
