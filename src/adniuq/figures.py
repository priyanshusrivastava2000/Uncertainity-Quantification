"""Every figure the manuscript prints, drawn at the size it is printed at.

A figure that is drawn 7 inches wide and then dropped into a 2.4-inch column has
had its type reduced to a third of the size the author chose: 10.5pt of axis
label lands on the page as 3.4pt. Nothing in the figure itself is wrong, and
nothing in the LaTeX is wrong, but the reader has to zoom.

The fix is to stop scaling. Each figure here is created at exactly the width it
will occupy in the manuscript -- `TEXT_WIDTH_IN` for a full-width figure,
`HALF_WIDTH_IN` for one of a side-by-side pair -- and included at that same
width, so the scale factor is 1 and a point set here is a point on the page.
The sizes in `FS_*` are therefore real printed sizes, shared by every figure,
which is what makes the text across figures consistent.

Two consequences follow from drawing at true size, and both are deliberate:

  * No figure carries its own title or subtitle. There is no room for a 13.5pt
    heading in a 2.33-inch panel, and the LaTeX caption is the right place for
    it -- captions are typeset in the document's own font at the document's own
    size, which is the one thing an embedded raster title can never be.
  * Labels are short. Segment names moved out of the bars and into one shared
    legend, because a twelve-character label does not fit inside a half-inch
    bar at any legible size.

`bbox_inches="tight"` is never used when saving: it crops to the drawn content
and so silently changes the figure's width, which would undo the whole scheme.
Margins are set explicitly instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# page geometry

# rsos.cls sets \textwidth to 345pt, and a TeX point is 1/72.27in
TEXT_WIDTH_IN = 345.0 / 72.27          # 4.774in, a full-width figure
HALF_WIDTH_IN = 2.33                   # one of a pair, with \hfill between them

# ---------------------------------------------------------------------------
# type scale, in printed points, shared by every figure

FS_SMALL = 7.5    # tick labels, secondary annotation, legends
FS_BASE = 8.5     # data labels, category labels
FS_LABEL = 9.0    # axis labels
FS_EMPH = 9.5     # the few numbers or row names that carry the figure

DPI = 400

# ---------------------------------------------------------------------------
# palette

INK, MUTED, SURFACE = "#1a1a1a", "#6b6b6b", "#ffffff"
GRID = "#ececec"
RULE = "#c8c8c8"

CELL_COLOURS = {
    "high-correct": "#2c6fbb",
    "high-incorrect": "#c0392b",
    "low-correct": "#a9c8e8",
    "low-incorrect": "#e8b0a8",
}
# true outcome is a third encoding, and it must not be mistaken for either of the
# other two: CELL_COLOURS spends blue/red on right/wrong, and stage 8 spends
# blue/red on selected/not, so the outcome split gets its own pair
OUTCOME_COLOURS = {"converter": "#eb6834", "stable": "#4a3aa7"}


def _plt():
    """matplotlib, headless, with the shared type scale already applied."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": FS_BASE,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_BASE,
        "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL,
        "legend.fontsize": FS_SMALL,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "axes.linewidth": 0.6,
    })
    return plt


def _bare(ax, *, grid_axis="y"):
    """The house style: no spines, no tick marks, one faint grid."""
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, length=0, pad=2)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _save(fig, out_path: Path) -> None:
    fig.savefig(out_path, dpi=DPI, facecolor=SURFACE)
    import matplotlib.pyplot as plt

    plt.close(fig)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# stage 09: how the held-out AUC moves across resampled splits


def plot_auc_distribution(data, labels, out_path: Path) -> None:
    """One box per model over the resampled splits, widest spread last."""
    plt = _plt()

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.75))
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0.118, 0.145, 0.875, 0.835])
    _bare(ax)

    box = ax.boxplot(data, vert=True, widths=0.5, patch_artist=True,
                     medianprops={"color": INK, "linewidth": 1.1},
                     whiskerprops={"color": MUTED, "linewidth": 0.7},
                     capprops={"color": MUTED, "linewidth": 0.7},
                     flierprops={"markeredgecolor": MUTED, "markersize": 2.5,
                                 "markeredgewidth": 0.6})
    for patch in box["boxes"]:
        patch.set_facecolor("#d6e4f2")
        patch.set_edgecolor(MUTED)
        patch.set_linewidth(0.7)

    rng = np.random.default_rng(0)
    for i, values in enumerate(data, start=1):
        jitter = rng.normal(0, 0.045, size=len(values))
        ax.plot(np.full(len(values), i) + jitter, values, "o", markersize=2.4,
                color=CELL_COLOURS["high-correct"], alpha=0.55, markeredgewidth=0)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(
        [f"{label}\n{values.mean():.3f} $\\pm$ {values.std(ddof=1):.3f}"
         for label, values in zip(labels, data)],
        fontsize=FS_SMALL, color=INK,
    )
    ax.set_ylabel("ROC-AUC on the held-out split", fontsize=FS_LABEL, color=INK)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# stages 10 and 11: what the next model does with the patients handed to it

# the four states a patient can be in after the target model has seen them; fixed
# so that both panels of a pair, and both chains, key the same colour to the same
# thing and one legend can serve them all
_HOP_KEY = (
    ("high & right", "high-correct"),
    ("high & wrong", "high-incorrect"),
    ("low & right", "low-correct"),
    ("low & wrong", "low-incorrect"),
)


def plot_hop(patients, source, target, source_label, target_label,
             out_path: Path) -> None:
    """Where the handed-on patients sit before and after the next model.

    The segment names live in the legend rather than inside the bars: at this
    width a bar is about half an inch across and "high & right" is not.
    """
    plt = _plt()
    from matplotlib.patches import Patch

    became = patients["became_confident"].to_numpy() == 1
    s_correct = patients[f"{source}_correct"].to_numpy() == 1
    t_correct = patients[f"{target}_correct"].to_numpy() == 1
    n = len(patients)

    fig = plt.figure(figsize=(HALF_WIDTH_IN, 2.55))
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0.165, 0.295, 0.825, 0.685])
    _bare(ax)

    columns = [
        (f"{source_label}\n(all low conf.)", [
            (int(s_correct.sum()), CELL_COLOURS["low-correct"]),
            (int((~s_correct).sum()), CELL_COLOURS["low-incorrect"]),
        ]),
        (target_label, [
            (int((became & t_correct).sum()), CELL_COLOURS["high-correct"]),
            (int((became & ~t_correct).sum()), CELL_COLOURS["high-incorrect"]),
            (int((~became & t_correct).sum()), CELL_COLOURS["low-correct"]),
            (int((~became & ~t_correct).sum()), CELL_COLOURS["low-incorrect"]),
        ]),
    ]
    for x, (_label, segments) in enumerate(columns):
        bottom = 0
        for value, colour in segments:
            if not value:
                continue
            ax.bar(x, value, bottom=bottom, width=0.62, color=colour,
                   edgecolor=SURFACE, linewidth=1.0)
            dark = colour in (CELL_COLOURS["high-correct"],
                              CELL_COLOURS["high-incorrect"])
            if value < 0.07 * n:  # too thin to hold the number
                ax.text(x + 0.35, bottom + value / 2.0, f"{value}", ha="left",
                        va="center", fontsize=FS_SMALL, color=INK)
            else:
                ax.text(x, bottom + value / 2.0, f"{value}", ha="center",
                        va="center", fontsize=FS_BASE,
                        color=("#ffffff" if dark else INK))
            bottom += value

    ax.set_xticks([0, 1])
    ax.set_xlim(-0.55, 1.65)
    ax.set_xticklabels([c[0] for c in columns], fontsize=FS_SMALL, color=INK)
    ax.set_ylabel("patients", fontsize=FS_LABEL, color=INK)

    ax.legend(
        handles=[Patch(facecolor=CELL_COLOURS[key], label=label)
                 for label, key in _HOP_KEY],
        loc="upper center", bbox_to_anchor=(0.46, -0.145), ncol=2,
        frameon=False, fontsize=FS_SMALL, labelcolor=INK,
        handlelength=1.0, handleheight=0.9, handletextpad=0.4,
        columnspacing=1.2, labelspacing=0.35,
    )
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# stage 12: what a dearer test would do to the calls the cheap one kept


def plot_audit(patients, source, target, source_label, target_label,
               out_path: Path) -> None:
    """Correct calls the source keeps, what the target breaks, what it rescues."""
    plt = _plt()

    s_correct = patients[f"{source}_correct"].to_numpy() == 1
    t_correct = patients[f"{target}_correct"].to_numpy() == 1

    start = int(s_correct.sum())
    broken = int((s_correct & ~t_correct).sum())
    rescued = int((~s_correct & t_correct).sum())
    finish = int(t_correct.sum())
    after_broken = start - broken

    fig = plt.figure(figsize=(HALF_WIDTH_IN, 2.45))
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes([0.175, 0.175, 0.815, 0.805])
    _bare(ax)

    # (x, bottom, height, colour, tick label, value text)
    bars = [
        (0, 0, start, CELL_COLOURS["high-correct"],
         f"{source_label}\nright", f"{start}"),
        (1, after_broken, broken, CELL_COLOURS["high-incorrect"],
         "broken", f"-{broken}"),
        (2, after_broken, rescued, CELL_COLOURS["low-correct"],
         "rescued", f"+{rescued}"),
        (3, 0, finish, CELL_COLOURS["high-correct"],
         f"{target_label}\nright", f"{finish}"),
    ]
    for x, bottom, height, colour, _label, value in bars:
        ax.bar(x, height, bottom=bottom, width=0.6, color=colour,
               edgecolor=SURFACE, linewidth=1.0)
        ax.text(x, bottom + height + 0.02 * start, value, ha="center", va="bottom",
                fontsize=FS_BASE, fontweight="bold", color=INK)

    # connectors between the running totals
    for x0, y in ((0, start), (1, after_broken), (2, after_broken + rescued)):
        ax.plot([x0 + 0.3, x0 + 1 - 0.3], [y, y], color=RULE,
                linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)

    ax.set_xticks(range(4))
    ax.set_xlim(-0.62, 3.62)
    ax.set_xticklabels([b[4] for b in bars], fontsize=FS_SMALL, color=INK)
    ax.set_ylabel("correct calls", fontsize=FS_LABEL, color=INK)
    ax.set_ylim(0, start * 1.24)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# stages 10 and 11: where each model's scores actually sit


def plot_score_ridgeline(probabilities, labels, converter, hi, out_path: Path) -> None:
    """One shared logistic link, and under it how each model's scores are spread.

    Plotted against its own linear predictor, every logistic model has the *same*
    sigmoid - that is an identity, not a finding - so the curve is drawn once, at
    the top, and the rows below carry what actually differs between models: the
    distribution of the score itself.

    Read down the chain and the distribution spreads outward. MMSE is a narrow
    spike that barely reaches the gate; each test bought pushes more patients into
    the tails, which is the same fact the coverage table reports, shown as a
    mechanism rather than a count. Splitting each row by true outcome adds the
    second half of it: the classes pull apart as well as spread.
    """
    plt = _plt()
    from scipy.stats import gaussian_kde

    converter = np.asarray(converter) == 1
    n = len(converter)
    gate_x = float(logit(np.array([hi]))[0])

    reach = max(float(np.abs(logit(p)).max()) for p in probabilities)
    xlim = float(np.ceil((reach * 1.08) * 2.0) / 2.0)
    grid = np.linspace(-xlim, xlim, 512)

    # Weighting each class density by its share makes the two fills sum to the row's
    # overall density, so the areas are patient counts rather than within-class
    # shape alone - otherwise the 36% converters would be drawn as tall as the 64%
    # stable and the row would overstate them.
    rows, peak = [], 0.0
    for p in probabilities:
        z = logit(p)
        bands = {}
        for label, mask in (("stable", ~converter), ("converter", converter)):
            d = gaussian_kde(z[mask])(grid) * (int(mask.sum()) / n)
            bands[label] = d
            peak = max(peak, float(d.max()))
        rows.append((z, bands))

    n_rows = len(rows)
    fig, axes = plt.subplots(
        n_rows + 1, 1, sharex=True,
        figsize=(TEXT_WIDTH_IN, 0.95 + 0.62 * (n_rows + 1)),
        gridspec_kw={"height_ratios": [1.7] + [1.0] * n_rows},
    )
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes)

    def gate_marks(ax):
        for cut in (-gate_x, gate_x):
            ax.axvline(cut, color=RULE, linewidth=0.8, linestyle=(0, (3, 3)),
                       zorder=1)

    # top row: the link, drawn once because it is the same curve for every model
    top = axes[0]
    _bare(top, grid_axis=None)
    top.axhspan(1.0 - hi, hi, color="#f4f4f4", zorder=0)
    gate_marks(top)
    top.plot(grid, 1.0 / (1.0 + np.exp(-grid)), color=CELL_COLOURS["low-correct"],
             linewidth=1.3, zorder=2)
    top.set_ylim(0.0, 1.0)
    top.set_yticks([0.0, 0.5, 1.0])
    top.set_ylabel("P(converter)", fontsize=FS_LABEL, color=INK)
    top.set_title("the same link for every model", fontsize=FS_SMALL, color=MUTED,
                  pad=3)

    for ax, label, (z, bands) in zip(axes[1:], labels, rows):
        _bare(ax, grid_axis=None)
        ax.axvspan(-gate_x, gate_x, color="#f4f4f4", zorder=0)
        gate_marks(ax)

        for band in ("stable", "converter"):
            ax.fill_between(grid, bands[band], color=OUTCOME_COLOURS[band],
                            alpha=0.55, linewidth=0, zorder=2, label=band)
            ax.plot(grid, bands[band], color=OUTCOME_COLOURS[band],
                    linewidth=0.9, zorder=3)

        # one scale for every row, or MMSE's spike is stretched to match the broad
        # rows and the whole sharp-versus-flat comparison evaporates
        ax.set_ylim(0.0, peak * 1.12)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center",
                      fontsize=FS_BASE, fontweight="bold", color=INK, labelpad=6)
        pct = 100.0 * float(np.mean(np.abs(z) >= gate_x))
        ax.text(0.995, 0.90, f"sd {z.std(ddof=1):.2f}   {pct:.0f}% confident",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=FS_SMALL, color=MUTED)

    axes[1].legend(loc="upper left", frameon=False, fontsize=FS_SMALL,
                   handlelength=1.0, handletextpad=0.4, borderpad=0.1,
                   labelspacing=0.3, labelcolor=INK)

    for ax in axes:
        ax.set_xlim(-xlim, xlim)
    axes[-1].set_xlabel("linear predictor  (log-odds of conversion)",
                        fontsize=FS_LABEL, color=INK)

    # tight_layout, not fixed margins: the row labels run from "CSF" to
    # "MMSE+MRI+CSF", and only auto-fitting keeps the longest one on the canvas.
    # It changes the margins, never the figure size, so the printed scale holds.
    fig.tight_layout(pad=0.35, h_pad=0.25)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# stage 13: at every hop, who the confident calls were - right or wrong, stable or not


def _tint(hex_colour: str, t: float) -> tuple:
    """Blend from the surface towards `hex_colour`; t=0 is white, t=1 the full colour."""
    rgb = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(1.0 - t * (1.0 - rgb))


def plot_hop_outcome_map(counts, rows, cols, out_path: Path) -> None:
    """One 3x2 heatmap per hop: confident-correct / confident-incorrect / handed on,
    against the true label. Each column sums to the patients of that label who reached
    the hop, so a panel reads both as 'who were the confident calls' and 'where did the
    stables and converters go'.

    Correct cells shade in the blue and incorrect cells in the red that every other
    hop figure spends on right/wrong; the handed-on row is grey so it never competes.
    Shade scales are shared across hops, so a darker cell is a larger count anywhere.
    """
    plt = _plt()

    row_colour = {rows[0]: CELL_COLOURS["high-correct"],
                  rows[1]: CELL_COLOURS["high-incorrect"],
                  rows[2]: "#8a8a8a"}
    peak = {r: max(1, int(counts.loc[counts["group"] == r, "n"].max())) for r in rows}

    hops = sorted(counts["hop"].unique())
    fig, axes = plt.subplots(1, len(hops), figsize=(TEXT_WIDTH_IN, 2.35))
    fig.patch.set_facecolor(SURFACE)

    for ax, hop in zip(np.atleast_1d(axes), hops):
        block = counts[counts["hop"] == hop]
        first = block.iloc[0]
        _bare(ax, grid_axis=None)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                n = int(block.loc[(block["group"] == r) & (block["gold"] == c),
                                  "n"].iloc[0])
                t = 0.08 + 0.92 * (n / peak[r])
                face = _tint(row_colour[r], t)
                # gap between the confident rows and the handed-on row
                y = i + (0.18 if i == 2 else 0.0)
                ax.add_patch(plt.Rectangle((j + 0.03, y + 0.03), 0.94, 0.94,
                                           facecolor=face, edgecolor="none"))
                lum = 0.2126 * face[0] + 0.7152 * face[1] + 0.0722 * face[2]
                ax.text(j + 0.5, y + 0.5, f"{n}", ha="center", va="center",
                        fontsize=FS_EMPH if i < 2 else FS_BASE,
                        fontweight="bold" if i < 2 else "normal",
                        color="#ffffff" if lum < 0.5 else INK)

        ax.set_xlim(0, 2)
        ax.set_ylim(3.18, 0)
        ax.set_aspect("auto")
        ax.set_xticks([0.5, 1.5])
        ax.set_xticklabels(cols, fontsize=FS_SMALL, color=INK)
        ax.xaxis.set_ticks_position("top")
        ax.set_yticks([0.5, 1.5, 2.68])
        ax.set_yticklabels([r.replace(", ", "\n") for r in rows] if hop == hops[0]
                           else [], fontsize=FS_SMALL, color=INK)
        ax.set_xlabel(f"hop {hop}: {first['model']}\n"
                      f"{first['incoming_n']} in, {first['confident_n']} confident",
                      fontsize=FS_SMALL, color=INK, labelpad=4)

    fig.tight_layout(pad=0.35, w_pad=0.6)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# stage 16: confident / underconfident against correct / incorrect, one 2x2 per model


def plot_confidence_grid(panels, peak: int, out_path: Path) -> None:
    """One 2x2 heatmap per panel: confident / underconfident down the side, correct /
    incorrect across the top. `panels` is a list of (label, cells) with cells a 2x2
    array [[confident correct, confident incorrect], [underconfident correct,
    underconfident incorrect]].

    The correct column shades in the blue and the incorrect column in the red that
    every other figure spends on right/wrong. `peak` fixes the count at full shade, so
    passing one peak to several figures puts them on the same scale.
    """
    plt = _plt()

    hue = (CELL_COLOURS["high-correct"], CELL_COLOURS["high-incorrect"])
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(TEXT_WIDTH_IN * len(panels) / 3, 2.05))
    fig.patch.set_facecolor(SURFACE)

    for k, (ax, (label, cells)) in enumerate(zip(np.atleast_1d(axes), panels)):
        cells = np.asarray(cells, dtype=int)
        total = cells.sum()
        _bare(ax, grid_axis=None)
        for i in range(2):
            for j in range(2):
                n = int(cells[i, j])
                face = _tint(hue[j], 0.06 + 0.94 * n / max(1, peak))
                ax.add_patch(plt.Rectangle((j + 0.03, i + 0.03), 0.94, 0.94,
                                           facecolor=face, edgecolor="none"))
                lum = 0.2126 * face[0] + 0.7152 * face[1] + 0.0722 * face[2]
                ink = "#ffffff" if lum < 0.5 else INK
                ax.text(j + 0.5, i + 0.44, f"{n}", ha="center", va="center",
                        fontsize=FS_EMPH, fontweight="bold", color=ink)
                ax.text(j + 0.5, i + 0.72, f"{100.0 * n / total:.1f}%",
                        ha="center", va="center", fontsize=FS_SMALL, color=ink)

        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.set_xticks([0.5, 1.5])
        ax.set_xticklabels(["correct", "incorrect"], fontsize=FS_SMALL, color=INK)
        ax.xaxis.set_ticks_position("top")
        ax.set_yticks([0.5, 1.5])
        ax.set_yticklabels(["confident", "under-\nconfident"] if k == 0 else [],
                           fontsize=FS_SMALL, color=INK)
        ax.set_xlabel(f"{label}\n{total} patients", fontsize=FS_SMALL, color=INK,
                      labelpad=4)

    fig.tight_layout(pad=0.35, w_pad=0.6)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# stage 14 --calibrate: predicted probability against the observed conversion rate


def plot_reliability(panels, out_path: Path, n_bins: int = 8) -> None:
    """One reliability diagram per model on the test half. `panels` is a list of
    (label, gold, raw P, calibrated P); both curves use quantile bins, so every point
    holds the same number of patients. A calibrated model sits on the diagonal."""
    from sklearn.calibration import calibration_curve

    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.5))
    fig.patch.set_facecolor(SURFACE)
    styles = (("uncalibrated", MUTED, "o", "none"),
              ("Platt-calibrated", CELL_COLOURS["high-correct"], "o", None))

    for k, ax in enumerate(axes.flat):
        _bare(ax, grid_axis="both")
        if k >= len(panels):
            ax.axis("off")
            handles = [plt.Line2D([], [], color=c, marker=m, markersize=3.2, lw=1.1,
                                  markerfacecolor=f or c, label=lab)
                       for lab, c, m, f in styles]
            handles.append(plt.Line2D([], [], color=RULE, lw=0.8, ls="--",
                                      label="perfect calibration"))
            ax.legend(handles=handles, loc="center", frameon=False,
                      fontsize=FS_SMALL, labelcolor=INK)
            continue
        label, gold, raw, calibrated = panels[k]
        ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=RULE)
        for (lab, colour, marker, face), p in zip(styles, (raw, calibrated)):
            observed, predicted = calibration_curve(gold, p, n_bins=n_bins,
                                                    strategy="quantile")
            ax.plot(predicted, observed, marker=marker, markersize=3.2, lw=1.1,
                    color=colour, markerfacecolor=face or colour,
                    markeredgewidth=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=FS_BASE, color=INK, pad=3)
        if k % 3 == 0:
            ax.set_ylabel("observed conversion rate", fontsize=FS_SMALL, color=INK)
        if k >= 2:
            ax.set_xlabel("predicted P(converter)", fontsize=FS_SMALL, color=INK)

    fig.tight_layout(pad=0.35, w_pad=0.5, h_pad=0.6)
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# stage 18: ROC curves and probability distributions on the 50-50 test half

# the decision point at P = 0.5 on each probability scale the pipeline produces
OPERATING_POINTS = {
    "raw": ("raw probabilities", MUTED, "o", "none"),
    "corrected": ("prior-corrected", OUTCOME_COLOURS["converter"], "s", None),
    "calibrated": ("Platt-calibrated + corrected", CELL_COLOURS["high-correct"], "o", None),
}


def plot_roc_grid(panels, out_path: Path) -> None:
    """One ROC panel per model, two per row with the last centred. `panels` is a list of
    dicts with label, fpr, tpr, auc, lo, hi (the bootstrap 95% CI) and points, a
    {OPERATING_POINTS key: (fpr, tpr)} of where P = 0.5 falls on each scale. Every
    monotone recalibration leaves the curve where it is and only moves the point."""
    plt = _plt()
    from matplotlib.gridspec import GridSpec

    rows = (len(panels) + 1) // 2
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.25 * rows + 0.35))
    fig.patch.set_facecolor(SURFACE)
    grid = GridSpec(rows, 4, figure=fig)
    for k, panel in enumerate(panels):
        row, col = divmod(k, 2)
        alone = k == len(panels) - 1 and len(panels) % 2
        ax = fig.add_subplot(grid[row, 1:3] if alone else grid[row, 2 * col:2 * col + 2])
        _bare(ax, grid_axis="both")
        ax.plot([0, 1], [0, 1], ls="--", lw=0.7, color=RULE)
        ax.plot(panel["fpr"], panel["tpr"], lw=1.2, color=INK, drawstyle="steps-post")
        for key, (x, y) in panel["points"].items():
            _, colour, marker, face = OPERATING_POINTS[key]
            ax.plot(x, y, marker=marker, markersize=4.2, color=colour,
                    markerfacecolor=face or colour, markeredgewidth=1.0, ls="none",
                    zorder=3)
        ax.text(0.97, 0.05, f"AUC {panel['auc']:.3f}\n95% CI {panel['lo']:.3f}–"
                f"{panel['hi']:.3f}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_SMALL, color=INK)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.set_title(panel["label"], fontsize=FS_BASE, color=INK, pad=3)
        ax.set_xlabel("1 − specificity", fontsize=FS_SMALL, color=INK)
        ax.set_ylabel("sensitivity", fontsize=FS_SMALL, color=INK)

    used = {key for panel in panels for key in panel["points"]}
    handles = [plt.Line2D([], [], color=c, marker=m, markersize=4.2, ls="none",
                          markerfacecolor=f or c, label=lab)
               for key, (lab, c, m, f) in OPERATING_POINTS.items() if key in used]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=FS_SMALL, labelcolor=INK, title="decision point P = 0.5 on",
               title_fontsize=FS_SMALL, handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(pad=0.35, w_pad=0.4, h_pad=0.8, rect=(0, 0.06, 1, 1))
    _save(fig, out_path)


def plot_probability_grid(panels, out_path: Path, xlabel: str,
                          threshold: float = 0.5, band: tuple = (0.3, 0.7)) -> None:
    """P(converter) on the test half by true outcome, one panel per model, with the
    decision threshold and the underconfident band. `panels` is a list of
    (label, P, y with 1 = converter)."""
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 3.6))
    fig.patch.set_facecolor(SURFACE)
    bins = np.linspace(0, 1, 26)
    for k, ax in enumerate(axes.flat):
        _bare(ax, grid_axis="y")
        if k >= len(panels):
            ax.axis("off")
            handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GRID, label=
                                     f"underconfident band ({band[0]:g}–{band[1]:g})")]
            handles += [plt.Rectangle((0, 0), 1, 1, facecolor=OUTCOME_COLOURS[o],
                                      alpha=0.75, label=f"{o} (n={n})")
                        for o, n in (("stable", int((panels[0][2] == 0).sum())),
                                     ("converter", int((panels[0][2] == 1).sum())))]
            handles.append(plt.Line2D([], [], color=INK, lw=1.0,
                                      label=f"threshold {threshold:g}"))
            ax.legend(handles=handles, loc="center", frameon=False, fontsize=FS_SMALL,
                      labelcolor=INK, title=f"P(converter):\n{xlabel}", title_fontsize=FS_SMALL)
            continue
        label, p, y = panels[k]
        ax.axvspan(*band, color=GRID, zorder=0)
        for outcome, value in (("stable", 0), ("converter", 1)):
            ax.hist(p[y == value], bins=bins, color=OUTCOME_COLOURS[outcome],
                    alpha=0.75, edgecolor=SURFACE, linewidth=0.3)
        ax.axvline(threshold, color=INK, lw=1.0)
        ax.set_xlim(0, 1)
        ax.set_title(label, fontsize=FS_BASE, color=INK, pad=3)
        if k % 3 == 0:
            ax.set_ylabel("test patients", fontsize=FS_SMALL, color=INK)
        if k >= 2:
            ax.set_xlabel("P(converter)", fontsize=FS_SMALL, color=INK)
    fig.tight_layout(pad=0.35, w_pad=0.5, h_pad=0.6)
    _save(fig, out_path)
