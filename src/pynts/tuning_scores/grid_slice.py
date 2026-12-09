import time
import warnings
from itertools import combinations, product

import numpy as np
import pandas as pd
import pynapple as nap
from scipy.optimize import lsq_linear, minimize
from scipy.signal import find_peaks

from pynts.smoothing import gaussian_filter_nan

_SQRT3 = np.sqrt(3.0)

_RECIPROCAL = np.array(
    [
        [0.0, 2.0 / _SQRT3],
        [1.0, -1.0 / _SQRT3],
        [1.0, 1.0 / _SQRT3],
    ]
)

_LATTICE = np.array([[1.0, 0.0], [0.5, _SQRT3 / 2.0]])


def count_fields(rate: np.ndarray) -> int:
    """Count suprathreshold fields, merging closely spaced peaks."""
    rate = np.asarray(rate, dtype=float)
    if rate.size < 3 or not np.all(np.isfinite(rate)):
        return 0

    peaks, _ = find_peaks(rate)
    peaks = peaks[rate[peaks] > 0.25 * rate.max()]
    if peaks.size < 2:
        return int(peaks.size)

    centered = rate - rate.mean()
    autocorrelation = np.correlate(centered, centered, mode="full")
    autocorrelation = autocorrelation[rate.size - 1 :]
    troughs, _ = find_peaks(-autocorrelation)

    if troughs.size == 0:
        return int(peaks.size)

    half_width = troughs[0] / 2
    return int(1 + np.count_nonzero(np.diff(peaks) > half_width))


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
    """Infer a lattice slice, returning NaNs when fitting is not possible."""
    position = np.asarray(position, dtype=float)
    rate = np.asarray(rate, dtype=float)

    failed_result = {
        "field_spacing": np.nan,
        "slice_to_grid_angle": np.nan,
        "phase1": np.nan,
        "phase2": np.nan,
        "phase_origin": np.nan,
        "width_ratio": width_ratio,
        "train_correlation": np.nan,
        "background_rate": np.nan,
        "amplitude": np.nan,
        "position": position,
        "observed_rate": rate,
        "train_rate": np.full(position.shape, np.nan),
        "peak_frequencies": np.full(2, np.nan),
        "frequencies": np.full(position.size // 2 + 1, np.nan),
        "power": np.full(position.size // 2 + 1, np.nan),
    }

    if (
        position.ndim != 1
        or rate.shape != position.shape
        or position.size < 8
        or not np.all(np.isfinite(position))
        or not np.all(np.isfinite(rate))
    ):
        return failed_result

    failed_result["phase_origin"] = float(position[0])
    steps = np.diff(position)

    if steps[0] <= 0 or not np.allclose(steps, steps[0]):
        return failed_result

    if (
        not np.isfinite(width_ratio)
        or width_ratio <= 0
        or not 0 < spacing_tolerance < 1
    ):
        return failed_result

    distance = position - position[0]
    centered_rate = rate - rate.mean()
    rate_norm = np.linalg.norm(centered_rate)

    spectrum = np.fft.rfft(centered_rate)
    frequencies = np.fft.rfftfreq(rate.size, d=steps[0])
    power = np.abs(spectrum) ** 2
    power[0] = 0.0
    failed_result.update(frequencies=frequencies, power=power)

    if not np.isfinite(rate_norm) or rate_norm == 0:
        return failed_result

    target = centered_rate / rate_norm
    peaks, _ = find_peaks(power)
    if peaks.size < 2:
        return failed_result

    selected = np.sort(peaks[np.argsort(power[peaks])[-2:]])
    peak_frequencies = frequencies[selected]
    spectral_phases = np.angle(spectrum[selected]) / (2 * np.pi)

    starts = []

    # Enumerate assignments of the two strongest frequencies.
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

    # Boundary angles require phase multistarts.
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

        for parameters in (initial, optimized.x):
            loss = objective(parameters)
            if loss < best_loss:
                best_parameters = parameters.copy()
                best_loss = loss

    shape = profile(best_parameters)

    # Set the firing-rate scale after fitting geometry.
    design = np.column_stack([np.ones(rate.size), shape])
    background, amplitude = lsq_linear(
        design,
        rate,
        bounds=(0.0, np.inf),
    ).x

    return {
        "field_spacing": float(best_parameters[0]),
        "slice_to_grid_angle": float(best_parameters[1]),
        "phase1": float(best_parameters[2] % 1.0),
        "phase2": float(best_parameters[3] % 1.0),
        "phase_origin": float(position[0]),
        "width_ratio": width_ratio,
        "train_correlation": -best_loss,
        "background_rate": float(background),
        "amplitude": float(amplitude),
        "position": position,
        "observed_rate": rate,
        "train_rate": background + amplitude * shape,
        "peak_frequencies": peak_frequencies,
        "frequencies": frequencies,
        "power": power,
    }


def classify_grid_slice(
    grid_info: dict,
    null_distribution: dict,
    alpha: float = 0.01,
    min_fields: int = 3,
) -> dict:
    """Require sufficient fields and a significant test correlation."""
    score = grid_info["test_correlation"]
    eligible = bool(grid_info["field_count"] >= min_fields)
    null_scores = np.asarray(null_distribution["test_correlation"], dtype=float)
    null_scores = null_scores[np.isfinite(null_scores)]

    if not np.isfinite(score) or null_scores.size == 0:
        return {"sig": False, "p_val": np.nan, "eligible": eligible}

    p_value = float(
        (np.count_nonzero(null_scores >= score) + 1) / (null_scores.size + 1)
    )
    return {"sig": eligible and p_value <= alpha, "p_val": p_value}


def compute_grid_slice(
    session: dict,
    session_type: str,
    cluster: nap.TsGroup,
    bounds: tuple[float, float],
    epoch: nap.IntervalSet | None,
    bin_size: float = 1.0,
    smooth_sigma: float = 4.0,
    width_ratio: float = 0.15,
    spacing_tolerance: float = 0.25,
    is_shuffle: bool = False,
    plot: bool = False,
    trial_window: int = 30,
    trial_start: int | None = None,
) -> dict:
    """Fit stable training trials and evaluate on reserved later trials."""
    trials = session["trials"]
    if trial_window < 2:
        raise ValueError("trial_window must be at least 2.")

    evaluation_count = int(np.ceil(0.5 * trial_window))
    required_trials = trial_window + evaluation_count
    if len(trials) < required_trials:
        raise ValueError(f"Provide at least {required_trials} trials.")

    support = cluster.time_support.intersect(session["P"].time_support)
    if epoch is not None:
        support = support.intersect(epoch)
    support = support.intersect(session["moving"])

    bins = int((bounds[1] - bounds[0]) / bin_size)

    def compute_rate(epochs: nap.IntervalSet) -> tuple[np.ndarray, np.ndarray]:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Mean of empty slice",
                category=RuntimeWarning,
            )
            tc = nap.compute_tuning_curves(
                cluster,
                session["P"],
                bins=bins,
                range=bounds,
                epochs=epochs,
            )
            rate = gaussian_filter_nan(tc, sigma=smooth_sigma)

        position = np.asarray(tc.coords["0"], dtype=float)
        return position, np.asarray(rate.values[0], dtype=float)

    if trial_start is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            trial_rates = np.stack(
                [
                    compute_rate(trials[j : j + 1].intersect(support))[1]
                    for j in range(len(trials))
                ]
            )

        correlations = pd.DataFrame(trial_rates.T).corr(min_periods=10).to_numpy()
        pairs = np.triu_indices(required_trials, k=1)
        stability = np.full(len(trials) - required_trials + 1, -np.inf)

        for start in range(stability.size):
            stop = start + required_trials
            values = correlations[start:stop, start:stop][pairs]
            finite = np.isfinite(values)
            if finite.any():
                stability[start] = values[finite].mean()

        if not np.isfinite(stability).any():
            raise ValueError("No trial block has a defined stability score.")

        trial_start = int(stability.argmax())

    split = trial_start + trial_window
    stop = trial_start + required_trials
    training_trials = trials[trial_start:split]
    evaluation_trials = trials[split:stop]

    training_epoch = training_trials.intersect(support)
    evaluation_epoch = evaluation_trials.intersect(support)

    position, training_rate = compute_rate(training_epoch)
    _, evaluation_rate = compute_rate(evaluation_epoch)

    start_time = time.perf_counter()
    result = fit_slice_rate(
        position,
        training_rate,
        width_ratio=width_ratio,
        spacing_tolerance=spacing_tolerance,
    )
    run_time = time.perf_counter() - start_time

    # Evaluate the fixed training prediction.
    prediction = result["train_rate"]
    valid = np.isfinite(evaluation_rate) & np.isfinite(prediction)
    score = np.nan

    if valid.sum() >= 2:
        observed = evaluation_rate[valid]
        predicted = prediction[valid]
        observed = observed - observed.mean()
        predicted = predicted - predicted.mean()
        denominator = np.linalg.norm(observed) * np.linalg.norm(predicted)

        if denominator > 0:
            score = float(np.clip(observed @ predicted / denominator, -1.0, 1.0))

    if is_shuffle:
        return {"test_correlation": score}

    result.update(
        test_correlation=score,
        test_rate=evaluation_rate,
        field_count=count_fields(training_rate),
        run_time=run_time,
        _trial_start=trial_start,
    )

    if plot:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
        ax.plot(position, evaluation_rate, label="evaluation")
        ax.plot(position, prediction, label="training fit")
        ax.set(
            xlabel="position (cm)",
            ylabel="firing rate (Hz)",
            xlim=bounds,
            title=(
                f"Held-out correlation: {score:.3f}; "
                f"training fields: {result['field_count']}"
            ),
        )
        ax.legend()
        plt.show()

    return result
