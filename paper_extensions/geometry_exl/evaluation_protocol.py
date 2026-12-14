"""Evaluation adapter around the immutable, qualified EXL v3 extractor."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

PROTOCOL_ID = "tokareconbench.exl-geometry-extractor.v3"
EXTRACTOR_ID = "exl-wall-interior-critical-contour-v3"
PATCH_ID = "tokareconbench.exl-geometry-evaluation-patch.v3"

_V2 = None


def _load_v2():
    global _V2
    if _V2 is None:
        path = (Path(__file__).resolve().parents[1]
                / "geometry_protocol_v2_20260916" / "protocol.py")
        spec = importlib.util.spec_from_file_location("_exl_geometry_v2_for_v3", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        _V2 = module
    return _V2


def topology_v2_summary(records_path):
    return _load_v2().topology_v2_summary(records_path)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def score_frame(frame, prediction, *, geometry=False):
    row = _load_v2().score_frame_v2(frame, prediction, geometry=geometry)
    if geometry and isinstance(row.get("geometry"), dict):
        row["geometry"]["backend"] = EXTRACTOR_ID
        row["geometry"]["reference_protocol"] = PROTOCOL_ID
        row["geometry"]["prediction_policy"] = (
            "exl_v3_field_grid_wall_only_no_reference_access")
    return row


def install_patch():
    if os.environ.get("TOKARECONBENCH_GEOMETRY_PROTOCOL") != PROTOCOL_ID:
        return
    required = (
        "TOKARECONBENCH_GEOMETRY_V2_REFERENCE_STORE",
        "TOKARECONBENCH_GEOMETRY_V2_REFERENCE_SHA256",
        "TOKARECONBENCH_GEOMETRY_V2_REFERENCE_MODE",
        "TOKARECONBENCH_EXL_V3_CONFIG",
        "TOKARECONBENCH_EXL_V3_CONFIG_SHA256",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("incomplete EXL geometry v3 environment: " + ",".join(missing))
    import protocol as frozen
    v2 = _load_v2()

    config_path = Path(os.environ["TOKARECONBENCH_EXL_V3_CONFIG"]).resolve(strict=True)
    if sha256(config_path) != os.environ["TOKARECONBENCH_EXL_V3_CONFIG_SHA256"]:
        raise RuntimeError("EXL v3 frozen config SHA mismatch")
    config = frozen.load_config(config_path)

    def configured_extractor(psi, r, z, wall):
        return frozen.extract_geometry_v3(psi, r, z, wall, config=config)

    v2.PROTOCOL_ID = PROTOCOL_ID
    v2.PATCH_ID = PATCH_ID
    v2.backend.extract_geometry = configured_extractor
    v2.bench_evaluation.score_frame = score_frame
