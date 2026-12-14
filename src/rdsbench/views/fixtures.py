"""Small deterministic analytic fixtures for view/model smoke tests.

These fixtures are manufactured locally and are not EXL simulation samples.
They require no server data, raw reader, PTEFIT import, or Green operator.
"""

from __future__ import annotations

import math

from .schema import (
    CoilType,
    EXLSlice,
    SensorType,
    SmokeCoil,
    SmokeGeometry,
    SmokeSensor,
)


def analytic_exl_smoke_fixture() -> tuple[SmokeGeometry, EXLSlice]:
    """Return a symmetric post-canonicalization grid and one Basic slice."""

    # 17x17 is intentionally large enough for the four-level smoke U-Net while
    # remaining tiny compared with a 129x129 native EXL field.
    r_bar = tuple(-1.0 + index / 8.0 for index in range(17))
    z_bar = tuple(-1.0 + index / 8.0 for index in range(17))
    sdf: list[float] = []
    vessel: list[bool] = []
    target: list[float] = []
    for z in z_bar:
        for r in r_bar:
            signed_distance_proxy = 1.0 - math.sqrt((r / 0.92) ** 2 + (z / 0.82) ** 2)
            sdf.append(float(signed_distance_proxy))
            vessel.append(signed_distance_proxy >= 0.0)
            target.append(float(0.5 * r * r + 0.25 * z * z + 0.1 * r * z))

    geometry = SmokeGeometry(
        r_bar=r_bar,
        z_bar=z_bar,
        vessel_mask=tuple(vessel),
        wall_sdf_bar=tuple(sdf),
    )
    sample = EXLSlice(
        sensors=(
            SmokeSensor(
                sensor_type=SensorType.FLUX_LOOP,
                r_bar=-2.0 / 3.0,
                z_bar=0.0,
                direction_cos=0.0,
                direction_sin=0.0,
                orientation_valid=False,
                value=0.4,
                installed=True,
                valid=True,
                sigma=0.2,
                solver_weight=1.0,
            ),
            SmokeSensor(
                sensor_type=SensorType.FLUX_LOOP,
                r_bar=2.0 / 3.0,
                z_bar=0.0,
                direction_cos=0.0,
                direction_sin=0.0,
                orientation_valid=False,
                value=-0.3,
                installed=True,
                valid=False,
                sigma=None,
                solver_weight=1000.0,
            ),
            SmokeSensor(
                sensor_type=SensorType.MAGNETIC_PROBE,
                r_bar=0.0,
                z_bar=-0.5,
                direction_cos=1.0,
                direction_sin=0.0,
                orientation_valid=True,
                value=0.25,
                installed=True,
                valid=True,
                sigma=0.5,
                solver_weight=0.0,
            ),
            SmokeSensor(
                sensor_type=SensorType.MAGNETIC_PROBE,
                r_bar=0.0,
                z_bar=0.5,
                direction_cos=0.0,
                direction_sin=1.0,
                orientation_valid=True,
                value=-0.15,
                installed=True,
                valid=True,
                sigma=None,
                solver_weight=1.0,
            ),
            SmokeSensor(
                sensor_type=SensorType.MAGNETIC_PROBE,
                r_bar=0.0,
                z_bar=0.0,
                direction_cos=0.0,
                direction_sin=0.0,
                orientation_valid=False,
                value=9.0,
                installed=True,
                valid=True,
                sigma=0.01,
                solver_weight=1.0,
            ),
        ),
        coils=(
            SmokeCoil(
                coil_type=CoilType.CS,
                r_centroid_bar=0.0,
                z_centroid_bar=0.0,
                r_rms_spread_bar=0.05,
                z_rms_spread_bar=0.35,
                ampere_turn=1.25,
                nturns=100.0,
                multiplier=1.0,
                polarity=1,
                installed=True,
                valid=True,
            ),
            SmokeCoil(
                coil_type=CoilType.PF,
                r_centroid_bar=-2.0 / 3.0,
                z_centroid_bar=0.5,
                r_rms_spread_bar=0.08,
                z_rms_spread_bar=0.08,
                ampere_turn=-0.75,
                nturns=20.0,
                multiplier=1.0,
                polarity=-1,
                installed=True,
                valid=True,
            ),
            SmokeCoil(
                coil_type=CoilType.PF,
                r_centroid_bar=2.0 / 3.0,
                z_centroid_bar=-0.5,
                r_rms_spread_bar=0.08,
                z_rms_spread_bar=0.08,
                ampere_turn=0.9,
                nturns=20.0,
                multiplier=1.0,
                polarity=1,
                installed=True,
                valid=False,
            ),
        ),
        target_psi=tuple(target),
        target_mask=tuple(vessel),
    )
    return geometry, sample


__all__ = ["analytic_exl_smoke_fixture"]
