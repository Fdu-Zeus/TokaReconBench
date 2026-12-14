"""Raw-source adapters.

Only this namespace may know the MAST Zarr, ITER-like Parquet, or EXL HDF5
layouts.  Formal adapters stop at canonical records.  The separately named
EXL engineering-smoke bridge is an explicit, permanently non-formal exception.
"""

from __future__ import annotations

import importlib

from .exl_real import (
    EXL_REAL_CHANNEL_IDENTITY_STATUS,
    EXL_REAL_CONTRACT_ERROR,
    EXL_REAL_CONTRACT_VERSION,
    EXL_REAL_RELEASE_ID,
    EXL_REAL_UNIT_LINEAGE_STATUS,
    ExlRealContractError,
    ExlRealDependencyError,
    ExlRealFileProfile,
    ExlRealRawArray,
    ExlRealRawTarget,
    ExlRealSlice,
    ExlRealStabilityError,
    profile_exl_real_file,
    read_exl_real_slice,
)
from .exl_sim import (
    EXL_SIM_CONTRACT_ERROR,
    EXL_SIM_CONTRACT_VERSION,
    EXL_SIM_RELEASE_ID,
    ExlSimContractError,
    ExlSimDependencyError,
    ExlSimFileProfile,
    ExlSimSlice,
    ExlSimStabilityError,
    profile_exl_sim_file,
    read_exl_sim_slice,
)

_SMOKE_BRIDGE_EXPORTS = frozenset(
    {
        "EXL_ENGINEERING_SMOKE_BRIDGE_VERSION",
        "EXL_REAL_ENGINEERING_SMOKE_BRIDGE_VERSION",
        "EXL_ENGINEERING_SMOKE_GEOMETRY_ERROR",
        "EXL_ENGINEERING_SMOKE_REFUSED",
        "EXL_SMOKE_AMPERE_TURN_SCALE_A_TURN",
        "EXL_SMOKE_FLUX_SCALE_WB_PER_RAD",
        "EXL_SMOKE_PROBE_SCALE_T",
        "EXL_SMOKE_PSI_SCALE_WB_PER_RAD",
        "EXL_REAL_SMOKE_CURRENT_TURNS_SCALE_RAW",
        "EXL_REAL_SMOKE_FLUX_SCALE_RAW",
        "EXL_REAL_SMOKE_PROBE_SCALE_RAW",
        "EXL_REAL_SMOKE_PSI_SCALE_RAW",
        "ExlEngineeringSmokeBlocker",
        "ExlEngineeringSmokeDigests",
        "ExlEngineeringSmokeGeometryError",
        "ExlEngineeringSmokeProvenance",
        "ExlEngineeringSmokeRefused",
        "ExlEngineeringSmokeResult",
        "ExlRealEngineeringSmokeProvenance",
        "ExlRealEngineeringSmokeResult",
        "build_exl_real_engineering_smoke_sample",
        "build_exl_sim_engineering_smoke_sample",
    }
)


def __getattr__(name: str):
    """Load the Torch-dependent engineering bridge only when requested."""

    if name in _SMOKE_BRIDGE_EXPORTS:
        module = importlib.import_module(".exl_smoke_bridge", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "EXL_REAL_CHANNEL_IDENTITY_STATUS",
    "EXL_REAL_CONTRACT_ERROR",
    "EXL_REAL_CONTRACT_VERSION",
    "EXL_REAL_RELEASE_ID",
    "EXL_REAL_UNIT_LINEAGE_STATUS",
    "EXL_SIM_CONTRACT_ERROR",
    "EXL_SIM_CONTRACT_VERSION",
    "EXL_SIM_RELEASE_ID",
    "EXL_ENGINEERING_SMOKE_BRIDGE_VERSION",
    "EXL_REAL_ENGINEERING_SMOKE_BRIDGE_VERSION",
    "EXL_ENGINEERING_SMOKE_GEOMETRY_ERROR",
    "EXL_ENGINEERING_SMOKE_REFUSED",
    "EXL_SMOKE_AMPERE_TURN_SCALE_A_TURN",
    "EXL_SMOKE_FLUX_SCALE_WB_PER_RAD",
    "EXL_SMOKE_PROBE_SCALE_T",
    "EXL_SMOKE_PSI_SCALE_WB_PER_RAD",
    "EXL_REAL_SMOKE_CURRENT_TURNS_SCALE_RAW",
    "EXL_REAL_SMOKE_FLUX_SCALE_RAW",
    "EXL_REAL_SMOKE_PROBE_SCALE_RAW",
    "EXL_REAL_SMOKE_PSI_SCALE_RAW",
    "ExlEngineeringSmokeBlocker",
    "ExlEngineeringSmokeDigests",
    "ExlEngineeringSmokeGeometryError",
    "ExlEngineeringSmokeProvenance",
    "ExlEngineeringSmokeRefused",
    "ExlEngineeringSmokeResult",
    "ExlRealEngineeringSmokeProvenance",
    "ExlRealEngineeringSmokeResult",
    "ExlRealContractError",
    "ExlRealDependencyError",
    "ExlRealFileProfile",
    "ExlRealRawArray",
    "ExlRealRawTarget",
    "ExlRealSlice",
    "ExlRealStabilityError",
    "ExlSimContractError",
    "ExlSimDependencyError",
    "ExlSimFileProfile",
    "ExlSimSlice",
    "ExlSimStabilityError",
    "profile_exl_real_file",
    "profile_exl_sim_file",
    "read_exl_real_slice",
    "read_exl_sim_slice",
    "build_exl_real_engineering_smoke_sample",
    "build_exl_sim_engineering_smoke_sample",
]
