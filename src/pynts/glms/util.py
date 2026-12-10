from typing import Any, Self

import numpy as np
import pynapple as nap
from matplotlib.axes import Axes
from nemos.basis import BSplineEval, CyclicBSplineEval
from numpy.typing import ArrayLike
from scipy.ndimage import label, maximum_filter
from scipy.stats import wilcoxon
from skimage.segmentation import watershed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from pynts.bounds import apply_variable_bounds
from pynts.util import interpolate

FANCY_LABELS = {
    "S": "S",
    "H": "H",
    "T": "T",
    ("P_x", "P_y"): "P",
    "P": "P",
}


def plot_glm_fit(
    axs: list[Axes] | np.ndarray,
    tc: Any,
    session: dict,
    bin_size_sec: float,
    model: Pipeline,
) -> None:
    """Plot observed and predicted spatial tuning."""
    x_centers = tc.coords["0"].values
    y_centers = tc.coords["1"].values

    xx, yy = np.meshgrid(x_centers, y_centers)
    positions = np.column_stack([xx.ravel(), yy.ravel()])
    prediction = model.predict(positions) / bin_size_sec
    predicted_rate = prediction.reshape(xx.shape)

    extent = (
        x_centers.min(),
        x_centers.max(),
        y_centers.min(),
        y_centers.max(),
    )

    for ax, rate in zip(axs, (tc.values[0].T, predicted_rate)):
        ax.imshow(
            rate,
            origin="lower",
            extent=extent,
            cmap="turbo",
            aspect="auto",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    for spine in axs[1].spines.values():
        spine.set_color("#B2BEB5")
        spine.set_linewidth(2)


def make_feature(
    v: str,
    x: nap.Tsd | nap.TsdFrame,
    bounds: ArrayLike | None,
    y: nap.Tsd | nap.TsdFrame,
    epoch: nap.IntervalSet,
) -> nap.TsdFrame:
    """Interpolate, restrict, and apply variable bounds."""
    interpolated = interpolate(v, x, y).restrict(epoch)
    values = np.asarray(interpolated.values)

    if values.ndim == 1:
        values = values[:, None]

    if bounds is not None:
        values = apply_variable_bounds(values, v, bounds)

    return nap.TsdFrame(
        d=values,
        t=interpolated.times(),
        time_support=interpolated.time_support,
    )


def get_basis(
    var: str | list[str] | tuple[str, ...],
    bounds: ArrayLike,
    ranges: ArrayLike,
) -> tuple[BaseEstimator, dict[str, ArrayLike]]:
    """Create a basis and its pipeline parameter grid."""

    if isinstance(var, (list, tuple)) and len(var) == 1:
        var = var[0]

    if var == ("P_x", "P_y") or var == ["P_x", "P_y"]:
        basis = (
            BSplineEval(
                n_basis_funcs=int(np.ceil(ranges[0] / 5)),
                label="P_x",
                bounds=bounds[0],
            )
            * BSplineEval(
                n_basis_funcs=int(np.ceil(ranges[1] / 5)),
                label="P_y",
                bounds=bounds[1],
            )
        ).to_transformer()
        return basis, {}

    if var == "P":
        basis = CyclicBSplineEval(
            n_basis_funcs=int(np.ceil(ranges[0] / 5)),
            label="P",
            bounds=bounds[0],
        ).to_transformer()
        return basis, {}

    if var == "S":
        basis = BSplineEval(
            n_basis_funcs=int(np.ceil(ranges[0] / 2)),
            label="S",
            bounds=bounds[0],
        ).to_transformer()
        return basis, {}

    if var in ("H", "T"):
        basis = CyclicBSplineEval(
            n_basis_funcs=60,
            label=var,
            bounds=bounds[0],
        ).to_transformer()
        return basis, {}

    if var == "grid":
        hyperparams = {
            "basis__field_spacing": np.arange(
                0.2 * max(ranges),
                0.7 * max(ranges),
                2,
            ),
            "basis__orientation": np.linspace(
                0.0,
                np.pi / 3,
                15,
                endpoint=False,
            ),
        }
        return GridBasis(), hyperparams

    raise ValueError(f"Unknown variable to fit GLM for {var}.")


def wilcoxon_nan(
    a: ArrayLike,
    b: ArrayLike,
    alternative: str = "greater",
    zero_method: str = "zsplit",
    min_pairs: int = 3,
) -> float:
    """Run a paired Wilcoxon test after excluding NaN pairs."""
    a = np.asarray(a)
    b = np.asarray(b)
    valid = ~np.isnan(a) & ~np.isnan(b)

    if valid.sum() < min_pairs:
        return np.nan

    return float(
        wilcoxon(
            a[valid],
            b[valid],
            alternative=alternative,
            zero_method=zero_method,
        ).pvalue
    )


def _spatial_mesh(
    bounds: ArrayLike,
    resolution_cm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a regular spatial sampling grid."""
    bounds = np.asarray(bounds, dtype=float)
    xs = np.arange(bounds[0, 0], bounds[0, 1] + resolution_cm, resolution_cm)
    ys = np.arange(bounds[1, 0], bounds[1, 1] + resolution_cm, resolution_cm)
    return np.meshgrid(xs, ys, indexing="xy")


def compute_com(
    model: Pipeline,
    bounds: ArrayLike,
    resolution_cm: float = 2.0,
    thresh: float = 0.5,
) -> tuple[float, float]:
    """Compute the rate-weighted center above a relative threshold."""
    xx, yy = _spatial_mesh(bounds, resolution_cm)
    positions = np.column_stack([xx.ravel(), yy.ravel()])
    rate = model.predict(positions).reshape(xx.shape)
    rate = np.nan_to_num(rate, nan=0.0)

    weights = np.where(rate >= thresh * rate.max(), rate, 0.0)
    total = weights.sum()

    if total == 0:
        return np.nan, np.nan

    return (
        float((xx * weights).sum() / total),
        float((yy * weights).sum() / total),
    )


def count_fields_from_rate(
    rate: ArrayLike,
    bin_area: float,
    thresh: float = 0.5,
    plot: bool = False,
) -> tuple[int, float]:
    """Count watershed fields and return their mean local-threshold diameter."""
    rate = np.asarray(rate, dtype=float)
    valid = np.isfinite(rate) & (rate > 0)
    if not valid.any():
        return 0, np.nan
    rate = np.where(valid, rate, 0.0)
    peaks = valid & (rate == maximum_filter(rate, size=3))
    markers, _ = label(peaks)
    field_labels = watershed(-rate, markers=markers, mask=valid)
    areas = []
    measured_labels = np.zeros_like(field_labels)
    for field_id in np.unique(field_labels[peaks]):
        region = field_labels == field_id
        local_peak = rate[region].max()
        field = region & (rate >= thresh * local_peak)
        measured_labels[field] = field_id
        areas.append(np.count_nonzero(field) * bin_area)
    diameters = 2 * np.sqrt(np.asarray(areas) / np.pi)
    field_count = len(areas)
    mean_diameter = float(diameters.mean())
    if plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(8, 4),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        image = axes[0].imshow(
            rate.T,
            origin="lower",
            cmap="viridis",
            interpolation="nearest",
        )
        axes[0].set_title("Rate map")
        fig.colorbar(image, ax=axes[0], label="Firing rate")
        axes[1].imshow(
            rate.T,
            origin="lower",
            cmap="gray",
            interpolation="nearest",
        )
        axes[1].imshow(
            np.ma.masked_equal(measured_labels.T, 0),
            origin="lower",
            cmap="tab20",
            interpolation="nearest",
            alpha=0.7,
            vmin=0.5,
            vmax=field_labels.max() + 0.5,
        )
        peak_x, peak_y = np.nonzero(peaks)
        axes[1].scatter(
            peak_x,
            peak_y,
            marker="+",
            color="red",
            s=25,
            label="Local peaks",
        )
        axes[1].set_title(f"Measured regions ({thresh:.0%} of local peak)")
        axes[1].legend(frameon=False, fontsize="small")
        for ax in axes:
            ax.set(xlabel="x (bins)", ylabel="y (bins)")
        fig.suptitle(f"Fields: {field_count} | Mean diameter: {mean_diameter:.1f}")
        plt.show()
        plt.close(fig)
    return field_count, mean_diameter


def _as_array(x: ArrayLike) -> np.ndarray:
    return np.asarray(x.values if hasattr(x, "values") else x)
