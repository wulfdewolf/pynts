import time
import warnings
from itertools import product

import numpy as np
import pandas as pd
import pynapple as nap
from scipy.optimize import lsq_linear, minimize
from scipy.signal import find_peaks

from pynts.smoothing import gaussian_filter_nan

_SQRT3 = np.sqrt(3.0)


def estimate_field_size(
    spacing: np.ndarray,
    width_ratio: np.ndarray,
    background: np.ndarray,
    amplitude: np.ndarray,
    thresh: float = 0.5,
) -> np.ndarray:
    """Estimate isolated Gaussian field diameters."""
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = (thresh * (background + amplitude) - background) / amplitude
        diameter = 2 * spacing * width_ratio * np.sqrt(-2 * np.log(fraction))

    valid = (
        (spacing > 0)
        & (width_ratio > 0)
        & (amplitude > 0)
        & (fraction > 0)
        & (fraction < 1)
        & np.isfinite(diameter)
    )
    return np.where(valid, diameter, np.nan)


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
    track_length: float,
    width_ratio: float = 0.15,
    min_spacing: float = 10.0,
    n_spacing_starts: int = 12,
) -> dict:
    """Fit a lattice slice using globally bounded multistart optimization."""
    if not 0 < min_spacing < track_length:
        raise ValueError("Require 0 < min_spacing < track_length.")
    if n_spacing_starts < 2:
        raise ValueError("n_spacing_starts must be at least 2.")

    position = np.asarray(position, dtype=float)
    rate = np.asarray(rate, dtype=float)

    failed_result = {
        "field_spacing": np.nan,
        "field_size": np.nan,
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
        or not np.isfinite(width_ratio)
        or width_ratio <= 0
    ):
        return failed_result

    failed_result["phase_origin"] = float(position[0])
    steps = np.diff(position)
    if steps[0] <= 0 or not np.allclose(steps, steps[0]):
        return failed_result

    distance = position - position[0]
    centered_rate = rate - rate.mean()
    rate_norm = np.linalg.norm(centered_rate)

    # Retain spectral diagnostics without using them to constrain spacing.
    spectrum = np.fft.rfft(centered_rate)
    frequencies = np.fft.rfftfreq(rate.size, d=steps[0])
    power = np.abs(spectrum) ** 2
    power[0] = 0.0

    peaks, _ = find_peaks(power)
    selected = np.sort(peaks[np.argsort(power[peaks])[-2:]])
    peak_frequencies = np.full(2, np.nan)
    peak_frequencies[: selected.size] = frequencies[selected]

    failed_result.update(
        frequencies=frequencies,
        power=power,
        peak_frequencies=peak_frequencies,
    )

    if not np.isfinite(rate_norm) or rate_norm == 0:
        return failed_result

    target = centered_rate / rate_norm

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
        if not np.isfinite(norm) or norm == 0:
            return np.inf
        return -float(target @ prediction / norm)

    # Refine the three best coarse candidates at each spacing.
    starts = []
    angles = np.linspace(0.0, 30.0, 7)
    phases = (0.0, 0.25, 0.5, 0.75)

    for spacing in np.linspace(min_spacing, track_length, n_spacing_starts):
        candidates = np.array(
            [
                [spacing, angle, phase1, phase2]
                for angle, phase1, phase2 in product(angles, phases, phases)
            ]
        )
        losses = np.array([objective(candidate) for candidate in candidates])
        valid = np.flatnonzero(np.isfinite(losses))
        best = valid[np.argsort(losses[valid])[:3]]
        starts.extend(candidates[best])

    best_parameters = None
    best_loss = np.inf

    for initial in starts:
        bounds = [
            (min_spacing, track_length),
            (0.0, 30.0),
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

    if best_parameters is None:
        return failed_result

    shape = profile(best_parameters)
    design = np.column_stack([np.ones(rate.size), shape])
    background, amplitude = lsq_linear(
        design,
        rate,
        bounds=(0.0, np.inf),
    ).x

    spacing = float(best_parameters[0])
    field_size = estimate_field_size(
        np.asarray(spacing),
        np.asarray(width_ratio),
        np.asarray(background),
        np.asarray(amplitude),
    )

    return {
        "field_spacing": spacing,
        "field_size": float(field_size),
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
    alpha: float = 0.05,
    min_fields: int = 3,
) -> dict:
    """Require sufficient fitted fields and a significant test correlation."""
    score = grid_info["test_correlation"]
    eligible = bool(grid_info["field_count"] >= min_fields)
    null_scores = np.asarray(null_distribution["test_correlation"], dtype=float)
    null_scores = null_scores[np.isfinite(null_scores)]

    if not np.isfinite(score) or null_scores.size == 0:
        return {"sig": False, "p_val": np.nan, "eligible": eligible}

    p_value = float(
        (np.count_nonzero(null_scores >= score) + 1) / (null_scores.size + 1)
    )
    return {
        "sig": eligible and p_value <= alpha,
        "p_val": p_value,
        "eligible": eligible,
    }


def compute_grid_slice(
    session: dict,
    session_type: str,
    cluster: nap.TsGroup,
    bounds: tuple[float, float],
    epoch: nap.IntervalSet | None,
    bin_size: float = 1.0,
    smooth_sigma: float = 4.0,
    width_ratio: float = 0.15,
    min_spacing: float = 10.0,
    n_spacing_starts: int = 12,
    is_shuffle: bool = False,
    plot: bool = False,
    trial_window: int = 60,
    trial_start: int | None = None,
) -> dict:
    """Select a stable trial block, then split it for fitting and evaluation."""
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

    track_length = bounds[1] - bounds[0]
    bins = int(track_length / bin_size)

    bin_edges = np.linspace(bounds[0], bounds[1], bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    def compute_rate(epochs: nap.IntervalSet) -> tuple[np.ndarray, np.ndarray]:
        empty_rate = np.full(bins, np.nan)

        if len(epochs) == 0:
            return bin_centers.copy(), empty_rate

        features = session["P"].restrict(epochs)
        if len(features) < 2:
            return bin_centers.copy(), empty_rate

        # Sampling-rate estimation needs a within-epoch timestamp difference.
        if len(features.time_diff(epochs=epochs)) == 0:
            return bin_centers.copy(), empty_rate

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Mean of empty slice",
                category=RuntimeWarning,
            )
            tc = nap.compute_tuning_curves(
                cluster,
                features,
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
        track_length=track_length,
        width_ratio=width_ratio,
        min_spacing=min_spacing,
        n_spacing_starts=n_spacing_starts,
    )
    run_time = time.perf_counter() - start_time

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
        field_count=count_fields(prediction),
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
                f"Evaluation correlation: {score:.3f}; "
                f"fitted fields: {result['field_count']}"
            ),
        )
        ax.legend()
        plt.show()

    return result
