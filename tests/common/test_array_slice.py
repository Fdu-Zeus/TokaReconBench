"""Native-array fast path preserves the immutable public slice contract."""
import numpy as np
import pytest

from rdsbench.views import schema
from rdsbench.views.schema import EXLSlice
from test_preprocessing import frame


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_array_slice_matches_strict_constructor_bits_and_row_major_order(dtype):
    sample = frame(3).sample
    # Transposed input exercises non-contiguous native EXL [R,Z] -> [Z,R].
    values = np.linspace(-1., 1., 129 * 129, dtype=dtype).reshape(129, 129).T
    values[0, 0] = -0.
    mask = (np.arange(values.size).reshape(values.shape) % 7 != 0).T
    strict = EXLSlice(sensors=sample.sensors, coils=sample.coils,
                     target_psi=tuple(values.ravel().tolist()), target_mask=tuple(mask.ravel().tolist()))
    fast = EXLSlice.from_arrays(sensors=sample.sensors, coils=sample.coils, target_psi=values, target_mask=mask)
    assert fast == strict
    assert np.asarray(fast.target_psi, dtype=np.float64).tobytes() == np.asarray(strict.target_psi, dtype=np.float64).tobytes()
    assert all(type(x) is float for x in fast.target_psi)
    assert all(type(x) is bool for x in fast.target_mask)
    values.fill(99); mask.fill(False)
    assert fast == strict  # Original arrays never remain mutable DTO storage.


def test_array_slice_validates_whole_arrays_without_scalar_pixel_checks(monkeypatch):
    sample = frame().sample
    def forbidden(*args):
        raise AssertionError("per-pixel Python validation ran")
    monkeypatch.setattr(schema, "_finite", forbidden)
    monkeypatch.setattr(schema, "_strict_bool", forbidden)
    result = EXLSlice.from_arrays(sensors=sample.sensors, coils=sample.coils,
        target_psi=np.zeros((129, 129), dtype=np.float64), target_mask=np.ones((129, 129), dtype=bool))
    assert len(result.target_psi) == 129 * 129


@pytest.mark.parametrize("bad", (np.nan, np.inf, -np.inf))
def test_array_slice_rejects_nonfinite_even_outside_mask(bad):
    sample = frame().sample
    with pytest.raises(ValueError, match="finite"):
        EXLSlice.from_arrays(sensors=sample.sensors, coils=sample.coils,
            target_psi=np.array([1., bad]), target_mask=np.array([True, False]))


def test_array_slice_rejects_untyped_masks_or_misaligned_shapes_and_strict_api_stays_strict():
    sample = frame().sample
    kwargs = {"sensors": sample.sensors, "coils": sample.coils}
    for mask in (np.array([1, 0]), np.array([True, False], dtype=object), [True, False]):
        with pytest.raises(TypeError, match="bool NumPy"):
            EXLSlice.from_arrays(**kwargs, target_psi=np.ones(2), target_mask=mask)
    with pytest.raises(ValueError, match="same 1D or 2D shape"):
        EXLSlice.from_arrays(**kwargs, target_psi=np.ones((1, 2)), target_mask=np.ones((2, 1), dtype=bool))
    with pytest.raises(TypeError, match="float16/32/64"):
        EXLSlice.from_arrays(**kwargs, target_psi=np.array([1, 2]), target_mask=np.ones(2, dtype=bool))
    with pytest.raises(TypeError, match="must be bool"):
        EXLSlice(**kwargs, target_psi=(1., 2.), target_mask=(True, 1))
    with pytest.raises(TypeError, match="finite real"):
        EXLSlice(**kwargs, target_psi=(True, 2.), target_mask=(True, True))
