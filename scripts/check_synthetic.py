"""Exercise the benchmark evaluator on an analytic field using only NumPy.

Run from the repository root with "python scripts/check_synthetic.py".
The expected errors follow from a polynomial, not from any model or dataset.
"""

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tokareconbench.common.evaluation import score_frame


def main():
    """Verify flux alignment, relative errors and missing-data semantics."""
    r = np.array([0.5, 0.8, 1.1, 1.6, 2.0, 2.7])
    z = np.array([-1.0, -0.35, 0.0, 0.6, 1.2])
    radius, height = np.meshgrid(r, z)
    flux = radius**2 + 2 * height**2 + radius
    # D* = d_RR - (1/R) d_R + d_ZZ. Quadratic stencils are exact here.
    source = 4 - 1 / radius
    mask = np.ones_like(flux, dtype=bool)
    mask[0, 1] = False
    flux[~mask] = np.nan

    def evaluate(prediction, rhs):
        metadata = {} if rhs is None else {
            "gs": {
                "rhs": rhs,
                "rhs_units": "T",
                "plasma_mask": mask,
                "provenance": "synthetic polynomial",
            }
        }
        frame = SimpleNamespace(
            r=r, z=z, metric_metadata=metadata,
            record={"sample_id": "analytic", "group_id": "synthetic"},
            sample=SimpleNamespace(target_psi=flux, target_mask=mask),
        )
        return score_frame(frame, prediction)

    metrics = ("Rel-L2", "gradient_relative_l2", "gs_operator_relative_l2", "E_GS")
    # A source mismatch only changes the equation residual. Missing source
    # information excludes that endpoint, whereas missing predictions fail.
    cases = [
        ("constant offset", flux + 7, source, (0.0,) * 4),
        ("10% gain", 1.1 * flux + 7, source, (0.1,) * 4),
        ("double RHS", flux, 2 * source, (0.0, 0.0, 0.0, 0.5)),
        ("no RHS", flux, None, (0.0, 0.0, 0.0, "EXCLUDED")),
        ("no prediction", None, source, ("FAIL",) * 4),
    ]
    print("Synthetic checks only. These are not paper or model scores.")
    print(f"{'Case':<18} {'Rel-L2':>10} {'Gradient':>10} {'Operator':>10} {'E_GS':>10}")
    for name, prediction, rhs, expected in cases:
        row = evaluate(prediction, rhs)
        cells = []
        for metric, target in zip(metrics, expected, strict=True):
            endpoint = row[metric]
            status, value = endpoint["status"], endpoint["value"]
            if isinstance(target, str):
                valid = status == target and value is None
            else:
                valid = status == "PASS" and math.isclose(value, target, abs_tol=1e-10)
            if not valid:
                raise AssertionError(f"{name}, {metric}: expected {target}, got {endpoint}")
            cells.append(status if value is None else f"{value:.6f}")
        print(f"{name:<18} " + " ".join(f"{cell:>10}" for cell in cells))
    print(f"PASS: {len(cases)} cases, {len(cases) * len(metrics)} checks")


if __name__ == "__main__":
    main()
