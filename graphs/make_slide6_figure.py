"""Draw the slide-6 figure: the four models and how GridSearchCV tunes them.

Run from the project folder:  .venv/Scripts/python graphs/make_slide6_figure.py
It reads the settings that are searched from pipeline/config.py (PARAM_GRIDS), so the picture always
matches the code. It saves graphs/result/slide6_models_tuning.png.
"""
import math
import sys

import matplotlib.pyplot as plt

from make_slide9_figure import BORDER, INK, INK_2, ROOT, SURFACE, box   # same look as the other figures

sys.path.insert(0, str(ROOT))
from pipeline import config   # noqa: E402  (needs the project folder on the path)

OUT = ROOT / "graphs" / "result" / "slide6_models_tuning.png"
BLUE, GRAY = "#2a78d6", "#a3a19a"   # tuned by GridSearchCV, reference

NAMES = {"C": "C", "n_neighbors": "neighbors", "weights": "weights",
         "n_estimators": "trees", "max_depth": "depth", "min_samples_leaf": "min leaf"}


def setting_lines(grid):
    """['C: 0.01, 0.1, 1, 10'] style lines, one per searched setting."""
    lines = []
    for key, values in grid.items():
        label = NAMES[key.replace("clf__", "")]
        lines.append(f"{label}: " + ", ".join("none" if v is None else str(v) for v in values))
    return lines


def arrow(ax, x, y_from, y_to):
    ax.annotate("", xy=(x, y_to), xytext=(x, y_from),
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.2, shrinkA=0, shrinkB=0))


def main():
    grids = config.PARAM_GRIDS
    models = [
        ("Baseline", "Always the most common track", GRAY, ["No settings, no tuning"], "–"),
        ("Logistic Regression", "Balanced class weights", BLUE, setting_lines(grids["Logistic Regression"]),
         math.prod(len(v) for v in grids["Logistic Regression"].values())),
        ("KNN", "Looks at the closest students", BLUE, setting_lines(grids["KNN"]),
         math.prod(len(v) for v in grids["KNN"].values())),
        ("Random Forest", "Many decision trees", BLUE, setting_lines(grids["Random Forest"]),
         math.prod(len(v) for v in grids["Random Forest"].values())),
    ]

    fonts = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]}
    with plt.rc_context(fonts):
        width, height = 10, 7.0            # the axes are in inches, so 1 unit = 1 inch
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")

        ax.text(0.3, 6.75, "Models and tuning", fontsize=18, fontweight="bold", color=INK, va="top")
        ax.text(0.3, 6.3, "Four models are compared on the 205 training responses. GridSearchCV tunes three of them.",
                fontsize=10.5, color=INK_2, va="top")

        panel_top, panel_bottom = 5.85, 1.15

        # ---- left: how GridSearchCV tunes a model ----------------------------------
        box(ax, 0.3, panel_bottom, 3.0, panel_top - panel_bottom, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
        ax.text(0.55, panel_top - 0.35, "How each model is tuned", fontsize=12, fontweight="bold",
                color=INK, va="center")
        steps = [
            ("205 training responses", "The 52 test responses stay hidden", False),
            ("Stratified 5-fold CV", "Train on 4 parts, validate on 1, 5 times", False),
            ("GridSearchCV", "Tries every setting combination", True),
            ("Best setting kept", "Highest macro F1, refit on all 205", False),
        ]
        step_h, step_gap = 0.75, 0.3
        step_top = panel_top - 0.65
        for i, (title, note, highlight) in enumerate(steps):
            top = step_top - i * (step_h + step_gap)
            box(ax, 0.5, top - step_h, 2.6, step_h, facecolor="white",
                edgecolor=BLUE if highlight else BORDER, linewidth=1.8 if highlight else 1)
            ax.text(0.7, top - 0.27, title, fontsize=10.5, fontweight="bold", color=INK, va="center")
            ax.text(0.7, top - 0.53, note, fontsize=9, color=INK_2, va="center")
            if i < len(steps) - 1:
                arrow(ax, 1.8, top - step_h + 0.02, top - step_h - step_gap + 0.02)

        # ---- right: the four models ------------------------------------------------
        x0, x1 = 3.75, 9.7
        name_x, settings_x, combos_x = x0 + 0.35, 6.25, x1 - 0.2
        ax.text(name_x, panel_top - 0.2, "Model", fontsize=10, color=INK_2, va="center")
        ax.text(settings_x, panel_top - 0.2, "Settings searched", fontsize=10, color=INK_2, va="center")
        ax.text(combos_x, panel_top - 0.2, "Combinations", fontsize=10, color=INK_2, va="center", ha="right")

        row_h, pitch = 0.9, 1.03
        first_top = panel_top - 0.5
        tuned_rows = []
        for i, (name, role, color, lines, combos) in enumerate(models):
            top = first_top - i * pitch
            mid = top - row_h / 2
            box(ax, x0, top - row_h, x1 - x0, row_h, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
            box(ax, x0 + 0.12, top - row_h + 0.12, 0.07, row_h - 0.24, radius=0.035, facecolor=color, edgecolor="none")
            ax.text(name_x, mid + 0.1, name, fontsize=11.5, fontweight="bold", color=INK, va="center")
            ax.text(name_x, mid - 0.14, role, fontsize=9, color=INK_2, va="center")
            for k, line in enumerate(lines):
                ax.text(settings_x, mid + (len(lines) - 1) * 0.1 - k * 0.2, line, fontsize=9.5, color=INK, va="center")
            ax.text(combos_x, mid, str(combos), fontsize=14, fontweight="bold" if combos != "–" else "normal",
                    color=INK if combos != "–" else INK_2, va="center", ha="right")
            if color == BLUE:
                tuned_rows.append((top, top - row_h))

        # bracket: the three tuned rows are the ones GridSearchCV searches
        bracket_top, bracket_bottom = tuned_rows[0][0], tuned_rows[-1][1]
        ax.plot([3.6, 3.6], [bracket_top - 0.05, bracket_bottom + 0.05], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.text(3.47, (bracket_top + bracket_bottom) / 2, "GridSearchCV", fontsize=9.5, color=INK_2,
                rotation=90, ha="center", va="center")

        # ---- bottom: how the winner is picked --------------------------------------
        box(ax, 0.3, 0.3, width - 0.6, 0.65, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
        ax.text(0.55, 0.7, "Scored by macro F1, averaged over the 5 folds", fontsize=11.5, fontweight="bold",
                color=INK, va="center")
        ax.text(0.55, 0.45, "Macro F1 is each track's F1 score averaged, so small tracks count as much as big ones.",
                fontsize=9.5, color=INK_2, va="center")

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, dpi=200, facecolor="white")
        plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
