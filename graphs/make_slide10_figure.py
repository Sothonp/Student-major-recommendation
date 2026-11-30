"""Draw the slide-10 summary figure: which groups of questions improve the model.

Run from the project folder:  .venv/Scripts/python graphs/make_slide10_figure.py
It reads results/ablation.csv, results/feature_importance.csv and results/cv_results.csv (made by
steps 5-7), so the numbers on the picture are always the real ones. It saves graphs/result/slide10_ablation.png.
"""
import matplotlib.pyplot as plt
import pandas as pd

from make_slide9_figure import BORDER, INK, INK_2, ROOT, SURFACE, box   # same look as the slide-9 figure

OUT = ROOT / "graphs" / "result" / "slide10_ablation.png"
SCENARIO_QUESTIONS = {"q15", "q16", "q17", "q18"}    # config.SCENARIO_COLS
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # same palette slots as the other figures


def points(value):
    """A change in macro F1 as signed percentage points, for example +6.2."""
    return f"{value * 100:+.1f}".replace("-", "−")


def main():
    ablation = pd.read_csv(ROOT / "results" / "ablation.csv")
    macro = ablation.pivot(index="model", columns="feature_set", values="macro_f1_mean")
    baseline = pd.read_csv(ROOT / "results" / "cv_results.csv", index_col=0).loc["Baseline", "macro_f1_mean"]
    importance = pd.read_csv(ROOT / "results" / "feature_importance.csv", index_col=0)["importance"]

    def gain(model, feature_set):
        return macro.loc[model, feature_set] - macro.loc[model, "ratings"]

    top3 = list(importance.sort_values(ascending=False).index[:3])
    if not set(top3) <= SCENARIO_QUESTIONS:
        raise ValueError(f"The 3 most important questions are {top3}: edit the slide text, they are not all scenarios.")
    scenario_share = importance[list(SCENARIO_QUESTIONS)].sum() / importance.sum()

    lr = "Logistic Regression"
    tiles = [
        ("Ratings only", BLUE, f"{macro.loc[lr, 'ratings'] * 100:.1f}%", "Macro F1 with the 14 ratings",
         f"Baseline {baseline * 100:.1f}%.\nThe initial prediction signal."),
        ("Adding scenario questions", ORANGE, f"{points(gain(lr, 'ratings+scenarios'))} pts",
         f"{macro.loc[lr, 'ratings'] * 100:.1f}% → {macro.loc[lr, 'ratings+scenarios'] * 100:.1f}% macro F1",
         f"KNN {points(gain('KNN', 'ratings+scenarios'))}, Random Forest "
         f"{points(gain('Random Forest', 'ratings+scenarios'))}.\nThe largest gain."),
        ("Adding engineered scores", AQUA, f"{points(gain(lr, 'ratings+scores'))} pts",
         f"{macro.loc[lr, 'ratings'] * 100:.1f}% → {macro.loc[lr, 'ratings+scores'] * 100:.1f}% macro F1",
         f"KNN {points(gain('KNN', 'ratings+scores'))}, Random Forest "
         f"{points(gain('Random Forest', 'ratings+scores'))}.\nNo consistent gain."),
    ]

    fonts = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]}
    with plt.rc_context(fonts):
        width, height = 10, 5.2            # the axes are in inches, so 1 unit = 1 inch
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")

        ax.text(0.3, 4.95, "Ablation: which groups of questions help", fontsize=18, fontweight="bold",
                color=INK, va="top")
        ax.text(0.3, 4.5, f"Macro F1 of {lr}, 5-fold cross-validation on the 205 training students. "
                "Each tile adds one group to the ratings.", fontsize=10.5, color=INK_2, va="top")

        gap = 0.25
        tile_w = (width - 0.6 - 2 * gap) / 3
        tile_y, tile_h = 1.45, 2.7
        top = tile_y + tile_h
        for i, (label, color, big, line, note) in enumerate(tiles):
            x = 0.3 + i * (tile_w + gap)
            box(ax, x, tile_y, tile_w, tile_h, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
            box(ax, x + 0.3, top - 0.3, 0.5, 0.07, radius=0.035, facecolor=color, edgecolor="none")  # color key
            ax.text(x + 0.3, top - 0.5, label, fontsize=12.5, color=INK_2, va="top")
            ax.text(x + 0.3, top - 1.2, big, fontsize=40, fontweight="bold", color=INK, va="center")
            ax.text(x + 0.3, top - 1.82, line, fontsize=11, color=INK_2, va="center")
            ax.text(x + 0.3, top - 2.05, note, fontsize=10, color=INK_2, va="top", linespacing=1.5)

        box(ax, 0.3, 0.35, width - 0.6, 0.85, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
        ax.text(0.6, 0.95, "Scenario questions contribute the most", fontsize=12.5, fontweight="bold",
                color=INK, va="center")
        ax.text(0.6, 0.62, f"{top3[0]}, {top3[1]} and {top3[2]} are the 3 most important questions. "
                f"The 4 scenario questions hold {scenario_share:.0%} of the Random Forest importance.",
                fontsize=10.5, color=INK_2, va="center")

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, dpi=200, facecolor="white")
        plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
