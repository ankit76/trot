"""Resolve historical low-level import paths after normal module lookup."""

import sys
from importlib import import_module
from importlib.abc import Loader
from importlib.util import spec_from_loader
from types import ModuleType

_RENAMES = {
    f"trot.{package}.{old}": f"trot.{package}.{new}"
    for package in ("trial", "meas")
    for old, new in (
        ("cisd_k", "cisd"),
        ("ucisd_k", "ucisd"),
        ("ucisd_k_modes", "ucisd_modes"),
        ("pt2ccsd", "ptccsd"),
        ("pt2uccsd", "ptuccsd"),
        ("ptuccsd_thouless", "ptuccsd"),
    )
}

# A few dense K entry points had a different signature or context default
# from the same name in the original four-index module.
_K_NAMES = {
    "trot.trial.cisd_k": {"overlap_r": "k_overlap_r"},
    "trot.trial.ucisd_k": {
        "overlap_r": "k_overlap_r",
        "_combined_pair_vector": "combined_pair_vector",
    },
    "trot.meas.cisd_k": {"build_meas_ctx": "build_k_meas_ctx"},
    "trot.meas.ucisd_k": {
        "build_meas_ctx": "build_k_meas_ctx",
        "build_dense_meas_ctx": "build_meas_ctx",
        "force_bias_kernel_rw_rh": "k_force_bias_rw_rh",
        "energy_kernel_rw_rh": "k_energy_rw_rh",
    },
}


class _DenseKAlias(ModuleType):
    """Forward historical names, including overrides, to the single implementation."""

    def __getattr__(self, name):
        return getattr(self._target, self._names.get(name, name))

    def __setattr__(self, name, value):
        if name.startswith("__"):
            super().__setattr__(name, value)
        else:
            setattr(self._target, self._names.get(name, name), value)

    def __delattr__(self, name):
        if name.startswith("__"):
            super().__delattr__(name)
        else:
            delattr(self._target, self._names.get(name, name))

    def __dir__(self):
        return sorted(set(dir(self._target)) | self._names.keys())


class _RenamedModuleFinder(Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _RENAMES:
            return spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Import lazily so importing trot itself stays JAX-free.
        name = module.__name__
        target = import_module(_RENAMES[name])
        if name in _K_NAMES:
            module.__dict__.update(_target=target, _names=_K_NAMES[name])
            module.__class__ = _DenseKAlias
            if name == "trot.meas.cisd_k":
                module.__dict__["__all__"] = [
                    "CisdKMeasCtx",
                    "build_meas_ctx",
                    "energy_kernel_rw_rh",
                    "force_bias_kernel_rw_rh",
                    "get_cisd_k_meas_cfg",
                    "make_cisd_k_meas_ops",
                ]
            else:
                module.__dict__["__all__"] = [key for key in dir(module) if not key.startswith("_")]
        else:
            sys.modules[name] = target


sys.meta_path.append(_RenamedModuleFinder())
