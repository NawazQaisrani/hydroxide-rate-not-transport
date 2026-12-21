"""Draw main Figs. 2-4 and Fig. S6 with 1.4:1 panels.

The plotting functions in pair_activity/ and main/ supply the data, uncertainties,
colours, limits and scales; this script sets the layout and legends.
"""
from pathlib import Path
from io import BytesIO
import hashlib
import importlib.util
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "plots"
OUT = ROOT / "figures/main"
spec = importlib.util.spec_from_file_location("archived_main_figures", SRC / "pair_activity/pair_activity_figures.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
m = r.m
plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "ps.fonttype":42})
MM = 1 / 25.4
RATIO = 1.4
PANEL_WIDTH = 64.0
PANEL_HEIGHT = PANEL_WIDTH / RATIO
FIG_WIDTH = 180.0
AUDIT = []


def axis_snapshot(fig):
    """Hash data artists independently of positions, labels and legend artists."""
    result = []
    for ax in fig.axes:
        h = hashlib.sha256()
        for line in ax.lines:
            for arr in [line.get_xdata(), line.get_ydata()]:
                h.update(np.asarray(arr, dtype=float).tobytes())
        for collection in ax.collections:
            for path in collection.get_paths():
                h.update(np.asarray(path.vertices, dtype=float).tobytes())
        result.append({"data_sha256": h.hexdigest(), "xlim": list(ax.get_xlim()),
                       "ylim": list(ax.get_ylim()), "xscale": ax.get_xscale(),
                       "yscale": ax.get_yscale(), "xticks": [float(x) for x in ax.get_xticks()],
                       "yticks": [float(y) for y in ax.get_yticks()]})
    return result


def panel_grid(rows, height=None):
    height = height if height is not None else (206.0 if rows == 3 else 82.0)
    fig = plt.figure(figsize=(FIG_WIDTH * MM, height * MM))
    aa = np.empty((rows, 2), dtype=object)
    # Use physical millimetres so every panel has exactly the same box shape.
    bottom = 14.0 if rows == 3 else 15.0
    top = 20.0
    gap = (height - bottom - top - rows * PANEL_HEIGHT) / max(rows - 1, 1)
    for i in range(rows):
        y = bottom + (rows - 1 - i) * (PANEL_HEIGHT + gap)
        for j, x in enumerate([20.0, 108.0]):
            ax = fig.add_axes([x / FIG_WIDTH, y / height,
                               PANEL_WIDTH / FIG_WIDTH, PANEL_HEIGHT / height])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(direction="out", width=.8, length=2.7, labelsize=7.3)
            for spine in ax.spines.values():
                spine.set_linewidth(.85)
            ax.text(-.17, 1.025, "abcdef"[2 * i + j], transform=ax.transAxes,
                    fontsize=9, weight="bold", va="bottom")
            aa[i, j] = ax
    for j, title in enumerate(["Aqueous KOH, 333 K", "AEM, 350 K"]):
        fig.text(([20.0, 108.0][j] + PANEL_WIDTH / 2) / FIG_WIDTH,
                 (height - 4.0) / height, title, fontsize=9,
                 ha="center", va="top")
    return fig, aa


def grids(rows, unused_height):
    # The correlation row in Figure 5 has its own x-axis title, requiring
    # additional space above the next row's two-line pathway legend.
    return panel_grid(rows, 212.0 if unused_height == 176 else None)


def axes(rows, unused_height, cols=2):
    assert cols == 2
    return panel_grid(rows)


def save_layout(fig, stem, unused=None):
    # Some archived functions call subplots_adjust after creating the grid.
    # Absolute-position axes retain their positions; panel labels/titles stay fixed.
    for i, ax in enumerate(fig.axes):
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        handles, labels = ax.get_legend_handles_labels()
        if stem == "Fig3_diffusion_budget" and i >= 4:
            handles, labels = [], []
        if handles:
            ncol = 2
            if stem == "Fig5_signed_memory_and_pathways" and i < 2:
                ncol = 1
            ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.025),
                      borderaxespad=0, frameon=False, ncol=ncol, fontsize=6.8,
                      columnspacing=.8, handlelength=1.25, labelspacing=.25)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        for line in ax.lines:
            line.set_linewidth(max(1.1, line.get_linewidth()))
        for collection in ax.collections:
            if isinstance(collection, matplotlib.collections.LineCollection):
                collection.set_linewidth(.85)
    # ACS two-column artwork, with the approved panel ratio unchanged.
    fig.set_size_inches(fig.get_figwidth()*170/180, fig.get_figheight()*170/180)
    for ax in fig.axes:
        if 'water' in ax.get_xlabel().lower() or 'Nominal' in ax.get_xlabel():
            ax.set_xlabel(r'Nominal loading, $w$', fontsize=8)
    if stem == "Fig5_signed_memory_and_pathways":
        fig.set_size_inches(fig.get_figwidth()*168/170, fig.get_figheight()*168/170)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues = []
    boxes = [ax.get_window_extent(renderer) for ax in fig.axes]
    ratios = [float(box.width / box.height) for box in boxes]
    assert all(abs(value - RATIO) < 1e-10 for value in ratios)
    # Every text element and legend must remain on canvas and clear of data axes.
    for artist in fig.findobj(matplotlib.text.Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        box = artist.get_window_extent(renderer)
        if box.x0 < -.5 or box.y0 < -.5 or box.x1 > fig.bbox.width + .5 or box.y1 > fig.bbox.height + .5:
            issues.append("off-canvas text: " + artist.get_text())
    for i, ax in enumerate(fig.axes):
        legend = ax.get_legend()
        if legend is not None:
            box = legend.get_window_extent(renderer)
            if any(box.overlaps(other) for other in boxes):
                issues.append(f"legend overlaps data axes: panel {i}")
            if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
                issues.append(f"legend outside canvas: panel {i}")
            for other in fig.axes:
                label = other.xaxis.label
                if label.get_visible() and label.get_text() and box.overlaps(label.get_window_extent(renderer)):
                    issues.append(f"legend overlaps x-axis title: panel {i}")
    assert not issues, (stem, issues)
    snapshot = axis_snapshot(fig)
    assert snapshot == BASELINE[stem], (stem, "plotted data or axis scales changed")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg", "png"]:
        buffer=BytesIO();fig.savefig(buffer,format=ext,dpi=600)
        output_stem = "Fig7_structural_vehicular_coupling" if stem == "Fig6_structural_vehicular_coupling" else stem
        path=OUT/f"{output_stem}.{ext}";temporary=path.with_suffix(path.suffix+'.complete')
        temporary.write_bytes(buffer.getvalue());temporary.replace(path)
    AUDIT.append({"figure": stem, "panel_width_over_height": ratios,
                  "data_and_axis_settings_unchanged": True,
                  "legends_clear_of_data_axes": True, "outside_canvas_text": [],
                  "source_data": snapshot})
    plt.close(fig)


BASELINE = {}


def capture(fig, stem, unused=None):
    BASELINE[stem] = axis_snapshot(fig)
    plt.close(fig)


def main():
    # Compare the actual plotting artists before and after changing layout.
    m.save, r.save = capture, capture
    m.fig3()
    r.fig4()
    m.fig5()
    r.cross()
    m.grids, r.axes, r.titles = grids, axes, lambda unused: None
    m.save, r.save = save_layout, save_layout
    m.fig3()
    r.fig4()
    m.fig5()
    r.cross()
    (ROOT / "main_figure_layout_checks.json").write_text(json.dumps(AUDIT, indent=2) + "\n")
    print("Updated four figures: all panel boxes 1.4:1; data, errors, limits and scales unchanged.")


if __name__ == "__main__":
    main()
