import time
from itertools import combinations, product

import numpy as np
import pynapple as nap
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear, minimize
from scipy.signal import find_peaks

from pynts.smoothing import gaussian_filter_nan

_SQRT3 = np.sqrt(3.0)

# Reciprocal lattice vectors for unit nearest-neighbor spacing.
_RECIPROCAL = np.array(
    [
        [0.0, 2.0 / _SQRT3],
        [1.0, -1.0 / _SQRT3],
        [1.0, 1.0 / _SQRT3],
    ]
)

# Rows are the two direct lattice vectors.
_LATTICE = np.array([[1.0, 0.0], [0.5, _SQRT3 / 2.0]])


def _slice_profile(
    distance: np.ndarray,
    spacing: float,
    angle_deg: float,
    phase: np.ndarray,
    width_ratio: float,
) -> np.ndarray:
    """Evaluate a Gaussian triangular lattice along a straight slice."""
    angle = np.deg2rad(angle_deg)
    direction = np.array(
        [
            np.cos(angle) - np.sin(angle) / _SQRT3,
            2.0 * np.sin(angle) / _SQRT3,
        ]
    )

    coordinates = distance[:, None] * direction / spacing + phase
    coordinates = (coordinates + 0.5) % 1.0 - 0.5

    radius = int(np.ceil(7 * width_ratio)) + 1
    offsets = np.array(list(product(range(-radius, radius + 1), repeat=2)))

    delta = coordinates[:, None, :] - offsets
    squared_distance = (
        delta[..., 0] ** 2 + delta[..., 0] * delta[..., 1] + delta[..., 1] ** 2
    )
    return np.exp(-squared_distance / (2 * width_ratio**2)).sum(axis=1)


def fit_slice_rate(
    position: np.ndarray,
    rate: np.ndarray,
    width_ratio: float = 0.15,
    spacing_tolerance: float = 0.25,
) -> dict:
    """Infer a lattice from a uniformly sampled, complete 1D rate map."""
    position = np.asarray(position, dtype=float)
    rate = np.asarray(rate, dtype=float)

    if (
        position.ndim != 1
        or rate.shape != position.shape
        or position.size < 8
        or not np.all(np.isfinite(position))
        or not np.all(np.isfinite(rate))
    ):
        raise ValueError("Provide matching finite 1D arrays with at least 8 bins.")

    steps = np.diff(position)
    if steps[0] <= 0 or not np.allclose(steps, steps[0]):
        raise ValueError("Positions must be increasing and uniformly spaced.")
    if width_ratio <= 0 or not 0 < spacing_tolerance < 1:
        raise ValueError("Require width_ratio > 0 and 0 < spacing_tolerance < 1.")

    distance = position - position[0]
    centered_rate = rate - rate.mean()
    rate_norm = np.linalg.norm(centered_rate)
    if rate_norm == 0:
        raise ValueError("The rate map must have spatial modulation.")

    target = centered_rate / rate_norm
    spectrum = np.fft.rfft(centered_rate)
    frequencies = np.fft.rfftfreq(rate.size, d=steps[0])
    power = np.abs(spectrum) ** 2
    power[0] = 0.0

    peaks, _ = find_peaks(power)
    if peaks.size < 2:
        raise ValueError("The rate map must have at least two spectral peaks.")

    selected = np.sort(peaks[np.argsort(power[peaks])[-2:]])
    peak_frequencies = frequencies[selected]
    spectral_phases = np.angle(spectrum[selected]) / (2 * np.pi)

    starts = []

    # Enumerate the three assignments of the two strongest frequencies.
    for pair in combinations(range(3), 2):
        reciprocal = _RECIPROCAL[list(pair)]
        direction = np.linalg.solve(reciprocal, peak_frequencies)
        angle = np.rad2deg(np.arctan2(direction[1], direction[0]))

        if not -1e-8 <= angle <= 30.0 + 1e-8:
            continue

        spacing = 1.0 / np.linalg.norm(direction)
        origin = np.linalg.solve(reciprocal, spectral_phases)
        phase = np.linalg.solve(_LATTICE.T, origin) % 1.0
        starts.append(np.array([spacing, np.clip(angle, 0.0, 30.0), *phase]))

    # Boundary slices have degenerate fundamental spectral projections.
    # Use phase multistarts rather than infer both phases from those peaks.
    for angle in (0.0, 30.0):
        for phase in product((0.0, 0.25, 0.5, 0.75), repeat=2):
            starts.append(np.array([1.0 / peak_frequencies[0], angle, *phase]))

    def profile(parameters: np.ndarray) -> np.ndarray:
        return _slice_profile(
            distance,
            spacing=parameters[0],
            angle_deg=parameters[1],
            phase=parameters[2:],
            width_ratio=width_ratio,
        )

    def objective(parameters: np.ndarray) -> float:
        prediction = profile(parameters)
        prediction -= prediction.mean()
        norm = np.linalg.norm(prediction)
        if norm == 0:
            return 1.0
        return -float(target @ prediction / norm)

    best_parameters = starts[0]
    best_loss = objective(best_parameters)

    for initial in starts:
        spacing, angle = initial[:2]
        bounds = [
            (
                spacing * (1 - spacing_tolerance),
                spacing * (1 + spacing_tolerance),
            ),
            (max(0.0, angle - 3.0), min(30.0, angle + 3.0)),
            (initial[2] - 0.5, initial[2] + 0.5),
            (initial[3] - 0.5, initial[3] + 0.5),
        ]
        optimized = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
        )

        # Retain the initialization if numerical refinement does not improve it.
        for parameters in (initial, optimized.x):
            loss = objective(parameters)
            if loss < best_loss:
                best_parameters = parameters.copy()
                best_loss = loss

    shape = profile(best_parameters)

    # Correlation determines geometry; this sets the firing-rate scale.
    design = np.column_stack([np.ones(rate.size), shape])
    background, amplitude = lsq_linear(
        design,
        rate,
        bounds=(0.0, np.inf),
    ).x

    return {
        "field_spacing": float(best_parameters[0]),
        "slice_to_grid_angle": float(best_parameters[1]),
        "phase": best_parameters[2:] % 1.0,
        "phase_origin": float(position[0]),
        "width_ratio": width_ratio,
        "fit_correlation": -best_loss,
        "background_rate": float(background),
        "amplitude": float(amplitude),
        "position": position,
        "observed_rate": rate,
        "fitted_rate": background + amplitude * shape,
        "peak_frequencies": peak_frequencies,
        "frequencies": frequencies,
        "power": power,
    }


def compute_grid_slice(
    session: dict,
    session_type: str,
    cluster: nap.TsGroup,
    bounds: tuple,
    epoch: nap.IntervalSet | None = None,
    bin_size: float = 1.0,
    smooth_sigma: float = 4.0,
    width_ratio: float = 0.15,
    spacing_tolerance: float = 0.25,
    plot: bool = False,
) -> dict:
    """Fit a lattice slice to one cell's moving-epoch 1D rate map."""
    support = cluster.time_support.intersect(session["P"].time_support)
    epoch = support if epoch is None else epoch.intersect(support)
    epoch = epoch.intersect(session["moving"])

    tc = nap.compute_tuning_curves(
        cluster,
        session["P"],
        bins=int((bounds[1] - bounds[0]) / bin_size),
        range=bounds,
        epochs=epoch,
    )

    if smooth_sigma > 0:
        rate = gaussian_filter_nan(tc, sigma=smooth_sigma / bin_size)

    bin_centers = tc.coords["0"]
    rate = rate.values[0]

    start_time = time.perf_counter()
    result = fit_slice_rate(
        bin_centers,
        rate,
        width_ratio=width_ratio,
        spacing_tolerance=spacing_tolerance,
    )
    result.update(
        run_time=time.perf_counter() - start_time,
    )

    if plot:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
        ax.plot(bin_centers, rate, label="observed")
        ax.plot(bin_centers, result["fitted_rate"], label="lattice slice")
        ax.set(xlabel="position (cm)", ylabel="firing rate (Hz)", xlim=bounds)
        ax.legend()
        plt.show()

    return result
