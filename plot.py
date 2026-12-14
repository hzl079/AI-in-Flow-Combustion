"""Headless plots for training and offline forecasts."""

import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from common import atomic_write, grid_to_extent


def _save(fig, path):
    try:
        atomic_write(Path(path), lambda pending: fig.savefig(pending, dpi=140, bbox_inches="tight"))
    finally:
        plt.close(fig)


def plot_data(field, coord=None, title="", cmap="jet", save=None) -> plt.Figure:
    """Plot a 2-D field with a (2,H,W) coordinate grid or a four-value extent.

    Args:
        field: two-dimensional array to display.
        coord: either a ``(2, H, W)`` grid or a four-value extent; optional.
        title: plot title.
        cmap: matplotlib colormap name.
        save: optional output path; the figure is closed after saving.

    Returns:
        The matplotlib Figure (saved to ``save`` when provided).
    """
    if coord is not None and np.ndim(coord) == 3:
        extent = grid_to_extent(coord, *np.shape(field))
    else:
        extent = coord
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    image = ax.imshow(field, extent=extent, origin="lower", aspect="auto", cmap=cmap)
    ax.set(title=title, xlabel="X", ylabel="Y")
    fig.colorbar(image, ax=ax)
    if save is not None:
        _save(fig, save)
    return fig


def plot_loss_curve(history, path, *, logy=False) -> None:
    """Save the training/validation loss curve from per-epoch history entries.

    Args:
        history: list of ``{"epoch", "train_loss", "val_loss", "lr"}`` entries.
        path: output PNG path.
        logy: use a logarithmic y-axis.
    """
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    epochs = [entry["epoch"] for entry in history]
    ax.plot(epochs, [entry["train_loss"] for entry in history], marker=".", label="Train")
    ax.plot(epochs, [entry["val_loss"] for entry in history], marker=".", label="Validation")
    ax.set(xlabel="Epoch", ylabel="Objective loss", title="Training and validation")
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    _save(fig, path)


def plot_mse_vs_step(steps, mse, path) -> None:
    """Save the normalized full-field MSE curve across forecast steps.

    Args:
        steps: forecast step numbers.
        mse: per-step normalized MSE values.
        path: output PNG path.
    """
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(steps, mse, marker=".")
    ax.set(xlabel="Forecast step", ylabel="Normalized full-field MSE", title="Error vs. forecast horizon")
    ax.grid(alpha=0.25)
    _save(fig, path)


def plot_field_triptych(truth, pred, variables, extent, step, path, *, synthetic) -> None:
    """Save per-variable ground truth / prediction / absolute error maps.

    Args:
        truth: one ground-truth frame (C, H, W).
        pred: one predicted frame (C, H, W).
        variables: channel names.
        extent: (xmin, xmax, ymin, ymax) for the axes.
        step: forecast step used in the title.
        path: output PNG path.
        synthetic: mark the figure as synthetic smoke data.
    """
    fig, axes = plt.subplots(len(variables), 3, figsize=(13, 2.1 * len(variables)),
                             squeeze=False, layout="constrained", sharex=True, sharey=True)
    for name, actual, forecast, (a, b, e) in zip(variables, truth, pred, axes):
        lo, hi = min(actual.min(), forecast.min()), max(actual.max(), forecast.max())
        settings = {"extent": extent, "origin": "lower", "aspect": "auto"}
        view = a.imshow(actual, cmap="viridis", vmin=lo, vmax=hi, **settings)
        b.imshow(forecast, cmap="viridis", vmin=lo, vmax=hi, **settings)
        err = e.imshow(np.abs(np.subtract(actual, forecast, dtype=np.float64)),
                       cmap="magma", vmin=0, **settings)
        a.set_ylabel(f"{name}\nY")
        fig.colorbar(view, ax=[a, b], pad=0.02)
        fig.colorbar(err, ax=e, pad=0.02)
    for ax, label in zip(axes[0], ("Ground truth", "Prediction", "Absolute error")):
        ax.set_title(label)
    for ax in axes[-1]:
        ax.set_xlabel("X")
    fig.suptitle(f"Forecast step {step}" + (" — synthetic smoke data" if synthetic else ""))
    _save(fig, path)


def plot_exit_curves(steps, outlet, sample_dt_seconds, path, *, verified) -> None:
    """Save the section-mean pressure/temperature time series, if any are defined.

    Args:
        steps: forecast step numbers.
        outlet: outlet metrics from :func:`metrics.rollout_metrics`.
        sample_dt_seconds: optional sampling interval in seconds.
        path: output PNG path.
        verified: whether channel/section labels are physically verified.
    """
    series = [(name, values) for name, values in outlet["variables"].items() if values is not None]
    if not series:
        return
    time = np.asarray(steps) * (1 if sample_dt_seconds is None else sample_dt_seconds)
    fig, axes = plt.subplots(len(series), 1, figsize=(7, 2.7 * len(series)),
                             squeeze=False, layout="constrained", sharex=True)
    for (name, values), ax in zip(series, axes[:, 0]):
        ax.plot(time, values["truth"], label="Ground truth")
        ax.plot(time, values["pred"], "--", label="Prediction")
        ax.set_ylabel(f"Mean {name}")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[-1, 0].set_xlabel("Time after last input (s)" if sample_dt_seconds is not None else "Forecast step")
    note = "" if verified else " (channel/section labels not physically verified)"
    fig.suptitle(f"Section mean at y index {outlet['y_index']}" + note)
    _save(fig, path)


def plot_fft(spectra, path) -> None:
    """Save the pressure-probe FFT power spectrum comparison.

    Args:
        spectra: ``{"frequency", "truth", "pred"}`` power arrays.
        path: output PNG path.
    """
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    f = spectra["frequency"][1:]
    ax.plot(f, spectra["truth"][1:], label="Ground truth")
    ax.plot(f, spectra["pred"][1:], "--", label="Prediction")
    ax.set(xlabel="Frequency (cycles / sampled frame)", ylabel="Windowed FFT power",
           title="Pressure probe spectrum (a peak need not imply a valid period)")
    ax.grid(alpha=0.25)
    ax.legend()
    _save(fig, path)
