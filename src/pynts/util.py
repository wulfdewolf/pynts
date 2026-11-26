import numpy as np
import pynapple as nap
from numpy.typing import ArrayLike
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter


def wrap_list(obj):
    return obj if isinstance(obj, list | tuple) else [obj]


def shift_circularly(arr, min_shift, max_shift):
    shift = np.random.randint(low=min_shift, high=max_shift, size=1)[0]
    shifted_arr = np.concatenate([arr[-shift:], arr[:-shift]])
    return shifted_arr


def interpolate(
    var: str,
    y: nap.Tsd | nap.TsdFrame,
    other: nap.Tsd | nap.TsdFrame | nap.Ts,
    *,
    unsigned: bool | None = None,
) -> nap.Tsd | nap.TsdFrame:
    if var not in {"H", "T"}:
        return y.interpolate(other)

    if unsigned is None:
        values = np.asarray(y.values)
        unsigned = not np.any(values[np.isfinite(values)] < 0)

    angles = np.arctan2(
        np.sin(y).restrict(other.time_support).interpolate(other).values,
        np.cos(y).restrict(other.time_support).interpolate(other).values,
    )
    if unsigned:
        angles %= 2 * np.pi

    return nap.TsdFrame(
        d=angles,
        t=other.times(),
        time_support=other.time_support,
    )


import numpy as np
import pynapple as nap
from scipy.interpolate import interp1d


def interpolate_nans(
    tsd: nap.Tsd | nap.TsdFrame,
    pkind: str = "linear",
    *,
    var: str | None = None,
    unsigned: bool | None = None,
) -> nap.Tsd | nap.TsdFrame:
    """Fill missing values; H and T are circular variables in radians."""
    times = tsd.times()
    values = np.asarray(tsd.values, dtype=float)
    is_frame = isinstance(tsd, nap.TsdFrame)
    values = values.copy() if is_frame else values[:, None].copy()
    circular = var in {"H", "T"}

    for column in range(values.shape[1]):
        finite_values = values[np.isfinite(values[:, column]), column]
        use_unsigned = not np.any(finite_values < 0) if unsigned is None else unsigned

        for start, end in tsd.time_support.values:
            indices = np.flatnonzero((times >= start) & (times <= end))
            t = times[indices]
            y = values[indices, column]
            valid = np.isfinite(y)

            if valid.all() or valid.sum() < 2:
                continue

            def evaluate(samples: np.ndarray) -> np.ndarray:
                return interp1d(
                    t[valid],
                    samples,
                    kind=pkind,
                    bounds_error=False,
                    fill_value="extrapolate",
                    assume_sorted=True,
                )(t[~valid])

            if circular:
                filled = np.arctan2(
                    evaluate(np.sin(y[valid])),
                    evaluate(np.cos(y[valid])),
                )
                if use_unsigned:
                    filled %= 2 * np.pi
            else:
                filled = evaluate(y[valid])

            values[indices[~valid], column] = filled

    if is_frame:
        return nap.TsdFrame(
            t=times,
            d=values,
            columns=tsd.columns,
            time_support=tsd.time_support,
        )

    return nap.Tsd(
        t=times,
        d=values[:, 0],
        time_support=tsd.time_support,
    )
