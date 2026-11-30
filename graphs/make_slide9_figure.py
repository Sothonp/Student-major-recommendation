"""Draw the slide-9 summary figure: the headline numbers of the final exam.

Run from the project folder:  .venv/Scripts/python graphs/make_slide9_figure.py
It reads results/test_results.csv and results/per_track.csv (made by step 6), so the numbers on the
picture are always the real ones. It saves graphs/result/slide9_final_exam.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "graphs" / "result" / "slide9_final_exam.png"

INK, INK_2, BORDER, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
# same colors as model_comparison.png: accuracy blue, macro F1 orange, top-2 green
TILES = [("accuracy", "Accuracy", "#2a78d6", None),
         ("macro_f1", "Macro F1", "#eb6834", "Each track counts equally"),
         ("top2", "Top-2 accuracy", "#1baf7a", "Real track is among the 2 suggested")]


def pct(value):
    return f"{value * 100:.1f}%"


def box(ax, x, y, w, h, radius=0.08, **style):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", **style))


def main():
    test = pd.read_csv(ROOT / "results" / "test_results.csv", index_col=0)
    model, baseline = test.loc["model"], test.loc["baseline"]
    per_track = pd.read_csv(ROOT / "results" / "per_track.csv", index_col=0)
    software = per_track.loc["Software Development"]
    found = round(software["recall"] * software["support"])

    fonts = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]}
    with plt.rc_context(fonts):
        width, height = 10, 4.8            # the axes are in inches, so 1 unit = 1 inch
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")

        ax.text(0.3, 4.55, "Final exam on the 52 hidden students", fontsize=18, fontweight="bold",
                color=INK, va="top")
        ax.text(0.3, 4.1, "The winning model (Logistic Regression) predicts students it never saw in training.",
                fontsize=10.5, color=INK_2, va="top")

        gap = 0.25
        tile_w = (width - 0.6 - 2 * gap) / 3
        tile_y, tile_h = 1.45, 2.25
        for i, (key, label, color, note) in enumerate(TILES):
            x = 0.3 + i * (tile_w + gap)
            box(ax, x, tile_y, tile_w, tile_h, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
            box(ax, x + 0.3, tile_y + tile_h - 0.3, 0.5, 0.07, radius=0.035,
                facecolor=color, edgecolor="none")  # color key
            ax.text(x + 0.3, tile_y + tile_h - 0.5, label, fontsize=12.5, color=INK_2, va="top")
            ax.text(x + 0.3, tile_y + 1.05, pct(model[key]), fontsize=44, fontweight="bold",
                    color=INK, va="center")
            ax.text(x + 0.3, tile_y + 0.62, f"Baseline {pct(baseline[key])}", fontsize=11, color=INK_2, va="center")
            if note is None:   # the accuracy tile carries the 95% interval instead of a note
                note = f"95% interval {pct(model['accuracy_ci_low'])}–{pct(model['accuracy_ci_high'])}"
            ax.text(x + 0.3, tile_y + 0.3, note, fontsize=10, color=INK_2, va="center")

        box(ax, 0.3, 0.35, width - 0.6, 0.75, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
        ax.text(0.6, 0.86, f"Software Development achieved {software['recall'] * 100:.0f}% recall",
                fontsize=12.5, fontweight="bold", color=INK, va="center")
        ax.text(0.6, 0.56, f"{found} of its {int(software['support'])} test students were found by the model.",
                fontsize=10.5, color=INK_2, va="center")

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, dpi=200, facecolor="white")
        plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
