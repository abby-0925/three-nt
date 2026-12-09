"""Summarize the adjusted PC1 effects and fit across atlases and follow-ups."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from three_nt_plot import VISITS, or_label, set_or_axis


ATLASES = (
    (156, "#2166a5", "o"),
    (256, "#a64f22", "s"),
    (356, "#087a6c", "D"),
)
NUMERIC_COLUMNS = ("n", "or", "or_ci_low", "or_ci_high", "lrt_p", "delta_aic")
INK = "#192936"
MUTED = "#5c6b78"
FIGURE_NAME = "mrs_ordinal_exclude4_summary"


def plot_summary(
    models: pd.DataFrame,
    output_dir: Path,
    *,
    subtitle: str | None = None,
) -> None:
    """Write a forest plot and ΔAIC panel from one model row per atlas and visit."""
    expected = pd.MultiIndex.from_product(
        [[tag for tag, _ in VISITS], [atlas for atlas, _, _ in ATLASES]],
        names=["timepoint", "atlas"],
    )
    table = models.set_index(["timepoint", "atlas"], verify_integrity=True).reindex(expected)
    estimates = table.reindex(columns=list(NUMERIC_COLUMNS)).apply(pd.to_numeric, errors="coerce").astype(float)
    odds, low, high = estimates["or"], estimates["or_ci_low"], estimates["or_ci_high"]
    usable = table["status"].eq("ok").fillna(False)
    finite_ci = np.isfinite(estimates[["or", "or_ci_low", "or_ci_high"]]).all(axis=1)
    valid_ci = usable & finite_ci & low.gt(0) & odds.ge(low) & odds.le(high)
    valid_aic = usable & np.isfinite(estimates["delta_aic"])
    or_limits = [1.0, *low[valid_ci], *high[valid_ci]] if valid_ci.any() else [0.8, 1.2]
    changes = estimates.loc[valid_aic, "delta_aic"]
    aic_low = min(0, changes.min()) if not changes.empty else -2
    aic_high = max(0, changes.max()) if not changes.empty else 2
    aic_padding = max(0.25, (aic_high - aic_low) * 0.1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(10.2, 5.5), facecolor="white")
        try:
            panels = fig.add_gridspec(
                1, 4, left=0.06, right=0.955, bottom=0.19, top=0.837,
                wspace=0.12, width_ratios=(1.25, 2.5, 2.05, 1.7),
            )
            labels = fig.add_subplot(panels[0])
            forest = fig.add_subplot(panels[1], sharey=labels)
            values = fig.add_subplot(panels[2], sharey=labels)
            aic = fig.add_subplot(panels[3], sharey=labels)
            labels.set_ylim(-0.72, 12.15)
            labels.set_axis_off()
            values.set_axis_off()

            for axis, neutral in ((forest, 1), (aic, 0)):
                axis.yaxis.set_visible(False)
                for spine in ("left", "right", "top"):
                    axis.spines[spine].set_visible(False)
                axis.spines["bottom"].set_color("#8795a3")
                axis.tick_params(axis="x", labelsize=9, length=3, color=MUTED)
                axis.axvline(neutral, color="#708090", linewidth=1, linestyle=(0, (3, 3)), zorder=1)
            set_or_axis(forest, or_limits)
            ticks = forest.get_xticks()
            if 1 not in ticks:
                ticks = sorted([*ticks, 1])
                forest.set_xticks(ticks, labels=[f"{tick:.3g}" for tick in ticks])
            aic.set_xlim(aic_low - aic_padding, aic_high + aic_padding)
            aic.xaxis.set_major_locator(MaxNLocator(nbins=4))

            label_transform = labels.get_yaxis_transform()
            value_transform = values.get_yaxis_transform()
            labels.text(0, 11.95, "Atlas / sample", transform=label_transform,
                        ha="left", va="center", fontweight="bold")
            values.text(0, 11.95, "OR (95% CI)", transform=value_transform,
                        ha="left", va="center", fontweight="bold")
            values.text(1, 11.95, "LR P", transform=value_transform,
                        ha="right", va="center", fontweight="bold")

            for group, (tag, visit) in enumerate(VISITS):
                first = 10 - 4 * group
                labels.text(0, first + 0.90, visit, transform=label_transform,
                            ha="left", va="center", fontweight="bold")
                if group:
                    for axis in (labels, forest, values, aic):
                        axis.axhline(first + 1.49, color="#e1e6ea", linewidth=0.7, zorder=0)
                for offset, (atlas, color, marker) in enumerate(ATLASES):
                    y = first - offset
                    key = (tag, atlas)
                    n, effect, left, right, p, delta = estimates.loc[key, list(NUMERIC_COLUMNS)]
                    sample = f" · n={int(n):,}" if np.isfinite(n) else ""
                    labels.text(0.055, y, f"4S{atlas}{sample}", transform=label_transform,
                                ha="left", va="center", color=color, fontsize=9)
                    if valid_ci.at[key]:
                        forest.errorbar(effect, y, xerr=[[effect - left], [right - effect]], fmt=marker,
                                        color=color, elinewidth=1.35, capsize=2.7, markersize=5.7, zorder=2)
                        estimate = f"{or_label(effect)} ({or_label(left)}–{or_label(right)})"
                    else:
                        estimate = "Unavailable"
                    values.text(0, y, estimate, transform=value_transform, va="center",
                                color=INK if valid_ci.at[key] else MUTED, fontsize=9)
                    if usable.at[key] and np.isfinite(p):
                        values.text(1, y, "<0.001" if p < 0.001 else f"{p:.3f}",
                                    transform=value_transform, ha="right", va="center", fontsize=9)
                    if valid_aic.at[key]:
                        aic.hlines(y, min(0, delta), max(0, delta), color=color, linewidth=1.15, zorder=2)
                        aic.plot(delta, y, marker=marker, color=color, markersize=5.7, zorder=3)

            fig.text(0.06, 0.946, "Neurotransmitter PC1 and follow-up mRS",
                     fontsize=16, fontweight="bold", ha="left", va="center")
            fig.text(0.06, 0.89, subtitle or "Atlas sensitivity after excluding four neurotransmitter maps",
                     fontsize=10, color=MUTED, ha="left", va="center")
            forest.set_xlabel("Adjusted OR for higher mRS\nper 1 SD of PC1", labelpad=6)
            aic.set_xlabel("ΔAIC from adding PC1", labelpad=6)
            fig.text(0.06, 0.047, "LR P is the likelihood-ratio test P value for adding PC1. "
                     "Negative ΔAIC favors adding PC1.\nExcluded maps are D1, D2, DAT and VAChT.",
                     fontsize=8.5, color=MUTED, ha="left", va="center", linespacing=1.4)
            for extension in ("png", "pdf"):
                fig.savefig(output_dir / f"{FIGURE_NAME}.{extension}", dpi=350)
        finally:
            plt.close(fig)
