"""Forest plot for matched C3 fixed-nine NT ordinal regression results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
import numpy as np
import pandas as pd


VISITS = (("m3", "3 months"), ("m6", "6 months"), ("m12", "12 months"))
MODALITIES = (
    ("FDC_ABS", "FDC-ABS–NT", "#2166a5", "o"),
    ("SDC", "SDC–NT", "#af5118", "s"),
    ("LESION", "Lesion–NT", "#00816d", "D"),
)
INTERVAL = ("or_per_input_unit", "or_per_input_unit_wald_low", "or_per_input_unit_wald_high")
ADJUSTMENT = {
    "original": "clinical covariates, CST lesion load and mean FDC",
    "both-means": "clinical covariates, CST lesion load, mean FDC and mean SDC",
}


def or_label(value):
    if 0.01 <= value < 100:
        return f"{value:.3f}"
    return f"{value:.3g}"


def set_or_axis(ax, limits):
    log_low, log_high = np.log([min(limits), max(limits)])
    padding = max(0.025, 0.08 * (log_high - log_low))
    lower, upper = np.exp([log_low - padding, log_high + padding])
    ax.set_xscale("log")
    ax.set_xlim(lower, upper)
    if upper / lower < 4:
        ticks = np.asarray(MaxNLocator(nbins=5).tick_values(lower, upper))
        ticks = ticks[(ticks >= lower) & (ticks <= upper)]
        if len(ticks):
            nearest = np.argmin(np.abs(ticks - 1))
            step = np.min(np.diff(ticks)) if len(ticks) > 1 else np.inf
            if abs(ticks[nearest] - 1) <= 0.52 * step:
                ticks[nearest] = 1
        else:
            ticks = [1]
    else:
        ticks = np.asarray(LogLocator(base=10, subs=(1, 2, 5)).tick_values(lower, upper))
        ticks = ticks[(ticks >= lower) & (ticks <= upper)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{tick:.3g}" for tick in ticks])
    ax.xaxis.set_minor_locator(NullLocator())


def plot_ordinal_forest(results: pd.DataFrame, out: Path, *, baseline: str) -> None:
    """Write a forest plot of the three PC1 odds ratios per follow-up."""
    expected = pd.MultiIndex.from_product(
        [[visit for visit, _ in VISITS], [mode for mode, *_ in MODALITIES]],
        names=["timepoint", "modality"],
    )
    table = results.set_index(["timepoint", "modality"], verify_integrity=True).reindex(expected)
    estimates = table.reindex(columns=list(INTERVAL)).apply(pd.to_numeric, errors="coerce")
    odds, low, high = (estimates[column] for column in INTERVAL)
    valid = (table["status"].eq("ok").fillna(False) & np.isfinite(estimates).all(axis=1)
             & low.gt(0) & odds.ge(low) & odds.le(high))
    limits = [1.0, *low[valid], *high[valid]]
    if not valid.any():
        limits.extend([0.8, 1.2])

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(8.1, 5.5), facecolor="white")
        try:
            panels = fig.add_gridspec(1, 3, left=0.07, right=0.96, bottom=0.18, top=0.85,
                                     wspace=0.085, width_ratios=(1.4, 2.7, 1.35))
            labels = fig.add_subplot(panels[0])
            forest = fig.add_subplot(panels[1], sharey=labels)
            values = fig.add_subplot(panels[2], sharey=labels)
            labels.set_ylim(-0.65, 12.5)
            labels.set_axis_off()
            values.set_axis_off()
            forest.yaxis.set_visible(False)
            for spine in ("left", "right", "top"):
                forest.spines[spine].set_visible(False)
            forest.spines["bottom"].set_color("#8795a3")
            forest.tick_params(axis="x", labelsize=9, length=3, color="#687581")
            set_or_axis(forest, limits)

            y_label = labels.get_yaxis_transform()
            y_value = values.get_yaxis_transform()
            forest.axvline(1, color="#637282", linewidth=1.1, linestyle=(0, (3, 3)), zorder=1)
            fig.text(0.07, 0.947, "Neurotransmitter PC1 and follow-up mRS", fontsize=16,
                     fontweight="bold", color="#142330", ha="left", va="center")
            values.text(0, 12.05, "OR (95% CI)", transform=y_value, va="center", fontweight="bold")

            for group, (tag, visit) in enumerate(VISITS):
                first = 10 - 4 * group
                available_n = table.loc[tag, "n_model"].dropna().unique()
                sample = f"  ·  N = {int(available_n[0]):,}" if len(available_n) == 1 else ""
                labels.text(0, first + 0.92, visit + sample, transform=y_label,
                            color="#192936", fontweight="bold", va="center", clip_on=False)
                if group:
                    forest.axhline(first + 1.42, color="#e1e6ea", linewidth=0.7, zorder=0)
                for offset, (mode, name, color, marker) in enumerate(MODALITIES):
                    y = first - offset
                    key = (tag, mode)
                    labels.text(0.055, y, name, transform=y_label, va="center", color=color)
                    if valid.at[key]:
                        effect, left, right = estimates.loc[key, list(INTERVAL)]
                        forest.errorbar(effect, y, xerr=[[effect - left], [right - effect]],
                                        fmt=marker, color=color, elinewidth=1.4, capsize=2.6,
                                        markersize=5.8, zorder=2)
                        values.text(0, y, f"{or_label(effect)} ({or_label(left)}–{or_label(right)})",
                                    transform=y_value, va="center", color="#192936")
                    else:
                        values.text(0, y, "Unavailable", transform=y_value, va="center", color="#687581")

            forest.set_xlabel("Odds ratio for higher mRS per 1 SD of PC1", labelpad=9)
            adjust = ADJUSTMENT.get(baseline, baseline)
            fig.text(0.07, 0.048, f"Ordinal logistic regression adjusted for {adjust}.",
                     fontsize=8.5, color="#465568", ha="left", va="center")
            for suffix in ("png", "pdf", "svg"):
                fig.savefig(out / f"pc1_mrs_forest.{suffix}", dpi=350)
        finally:
            plt.close(fig)
