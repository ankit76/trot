"""Public AFQMC entry points. JAX configuration is deferred until a driver is imported."""

from typing import TYPE_CHECKING

from . import _module_aliases as _module_aliases

if TYPE_CHECKING:
    from .afqmc import Afqmc, Afqmc as AFQMC
    from .cisd_workflow import CcModeConfig
    from .trial.builders import Estimator, Guide, make_estimator, make_guide

__all__ = ["Afqmc", "AFQMC", "CcModeConfig", "Guide", "Estimator", "make_guide", "make_estimator"]


def __getattr__(name):
    if name in ("Afqmc", "AFQMC"):
        from .afqmc import Afqmc

        return Afqmc
    if name == "CcModeConfig":
        from .cisd_workflow import CcModeConfig

        return CcModeConfig
    if name in ("Guide", "Estimator", "make_guide", "make_estimator"):
        from .trial import builders

        return getattr(builders, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
