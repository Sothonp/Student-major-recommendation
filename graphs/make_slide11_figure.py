"""Draw the slide-11 figure: which survey questions matter most to the Random Forest.

Run from the project folder:  .venv/Scripts/python graphs/make_slide11_figure.py
It reads results/feature_importance.csv (made by step 7), so the numbers on the picture are always the
real ones. It saves graphs/result/slide11_important_questions.png.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from make_slide9_figure import BORDER, INK, INK_2, ROOT, SURFACE, box   # same look as the other figures

OUT = ROOT / "graphs" / "result" / "slide11_important_questions.png"
SCENARIO_QUESTIONS = {"q15", "q16", "q17", "q18"}    # config.SCENARIO_COLS
ORANGE, GRAY = "#eb6834", "#a3a19a"                  # scenario = orange, as on slide 10; ratings fade to gray
SHOWN = 10                                           # how many of the 18 questions get a bar

# short topic of each question, from config.RATING_LABELS and config.SCENARIO_LABELS
TOPIC = {
    "q1": "Writing code", "q2": "AI and machine learning", "q3": "Data and statistics",
    "q4": "Cybersecurity", "q5": "Computer networks", "q6": "Servers and cloud",
    "q7": "Software systems", "q8": "UI and UX design", "q9": "Logical problems",
    "q10": "Investigating problems", "q11": "Numbers and patterns", "q12": "Building applications",
    "q13": "Managing systems", "q14": "Technology and creativity",
    "q15": "Semester project", "q16": "Dataset task", "q17": "Network failure", "q18": "Team responsibility",
}


def main():
    importance = pd.read_csv(ROOT / "results" / "feature_importance.csv", index_col=0)["importance"]
    ranked = importance.sort_values(ascending=False)
    top3 = list(ranked.index[:3])
    if not set(top3) <= SCENARIO_QUESTIONS:
        raise ValueError(f"The 3 most important questions are {top3}: edit the slide text, they are not all scenarios.")
    scenario_share = importance[list(SCENARIO_QUESTIONS)].sum() / importance.sum()
    shown = ranked.head(SHOWN)

    fonts = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]}
    with plt.rc_context(fonts):
        width, height = 10, 6.6            # the axes are in inches, so 1 unit = 1 inch
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")

        ax.text(0.3, 6.35, "Which questions matter most?", fontsize=18, fontweight="bold", color=INK, va="top")
        ax.text(0.3, 5.9, f"Random Forest importance of the {SHOWN} highest-ranked questions "
                f"(all {len(importance)} questions add up to 1.0).", fontsize=10.5, color=INK_2, va="top")

        # ---- the ranked bars -------------------------------------------------------
        card_y, card_h = 1.3, 4.2
        box(ax, 0.3, card_y, width - 0.6, card_h, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)

        # legend, top right of the card
        legend_x = 5.35
        for label, color in (("Scenario question", ORANGE), ("Rating question", GRAY)):
            box(ax, legend_x, card_y + card_h - 0.42, 0.18, 0.18, radius=0.04, facecolor=color, edgecolor="none")
            ax.text(legend_x + 0.28, card_y + card_h - 0.33, label, fontsize=10, color=INK_2, va="center")
            legend_x += 1.95

        baseline_x, max_len = 3.35, 5.2                  # bars start here; the longest bar is max_len inches
        scale = max_len / shown.iloc[0]
        top_row, pitch, bar_h = card_y + card_h - 0.95, 0.33, 0.2
        ax.plot([baseline_x, baseline_x], [top_row + 0.2, top_row - pitch * (SHOWN - 1) - 0.2],
                color=BORDER, linewidth=1, solid_capstyle="butt")
        for i, (question, value) in enumerate(shown.items()):
            y = top_row - i * pitch
            color = ORANGE if question in SCENARIO_QUESTIONS else GRAY
            length = value * scale
            ax.text(0.6, y, question.upper(), fontsize=11, fontweight="bold", color=INK, va="center")
            ax.text(1.15, y, TOPIC.get(question, ""), fontsize=10.5, color=INK_2, va="center")
            # 4px-style rounded tip, square where the bar meets the baseline
            box(ax, baseline_x, y - bar_h / 2, length, bar_h, radius=0.04, facecolor=color, edgecolor="none")
            ax.add_patch(Rectangle((baseline_x, y - bar_h / 2), 0.1, bar_h, facecolor=color, edgecolor="none"))
            ax.text(baseline_x + length + 0.12, y, f"{value:.3f}", fontsize=10.5, color=INK, va="center")

        # ---- the take-away ---------------------------------------------------------
        box(ax, 0.3, 0.3, width - 0.6, 0.8, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
        ax.text(0.6, 0.85, "Scenario-based questions are the strongest predictors", fontsize=12.5,
                fontweight="bold", color=INK, va="center")
        ax.text(0.6, 0.53, f"{top3[0].upper()}, {top3[1].upper()} and {top3[2].upper()} are the 3 most important questions. "
                f"The 4 scenario questions hold {scenario_share:.0%} of the importance.",
                fontsize=10.5, color=INK_2, va="center")

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, dpi=200, facecolor="white")
        plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
