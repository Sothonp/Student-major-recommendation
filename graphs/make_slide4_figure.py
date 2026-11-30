"""Draw the slide-4 figure: the dataset, from survey responses to the four IT tracks.

Run from the project folder:  .venv/Scripts/python graphs/make_slide4_figure.py
It reads results/class_balance.csv (made by step 6, students per track) and results/per_track.csv
(its support column is the number of test students per track), so the numbers on the picture are
always the real ones. It saves graphs/result/slide4_dataset.png.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from make_slide9_figure import BORDER, INK, INK_2, ROOT, SURFACE, box   # same look as the other figures

OUT = ROOT / "graphs" / "result" / "slide4_dataset.png"
TOTAL_RESPONSES = 320                       # rows in the Google Form sheet (step 1 log, docs/02_step1_preprocessing.md)
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a3a19a"   # training, testing, and the neutral tiles


def main():
    balance = pd.read_csv(ROOT / "results" / "class_balance.csv", index_col=0)["students"]
    test = pd.read_csv(ROOT / "results" / "per_track.csv", index_col=0)["support"]
    if set(balance.index) != set(test.index):
        raise ValueError("class_balance.csv and per_track.csv list different tracks.")
    balance = balance.sort_values(ascending=False)
    test = test.loc[balance.index]
    train = balance - test
    usable, n_train, n_test = int(balance.sum()), int(train.sum()), int(test.sum())

    fonts = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]}
    with plt.rc_context(fonts):
        width, height = 10, 8.5            # the axes are in inches, so 1 unit = 1 inch
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")

        ax.text(0.3, 8.22, "Survey and data preparation", fontsize=18, fontweight="bold", color=INK, va="top")
        ax.text(0.3, 7.77, "A Google Form with 18 questions plus each student's current or intended major.",
                fontsize=10.5, color=INK_2, va="top")
        ax.text(0.3, 7.5, "Surveyed: Year 4 students and professors with work experience.",
                fontsize=10.5, color=INK_2, va="top")

        # ---- three number tiles ----------------------------------------------------
        tiles = [
            ("Total responses", GRAY, f"{TOTAL_RESPONSES}", "Rows in the survey sheet"),
            ("Usable responses", GRAY, f"{usable}", f"{TOTAL_RESPONSES - usable} CS and ICT students set aside"),
            ("Training / Testing", None, f"{n_train} / {n_test}",
             f"{n_train / usable:.0%} train, {n_test / usable:.0%} test"),
        ]
        gap = 0.25
        tile_w = (width - 0.6 - 2 * gap) / 3
        tile_y, tile_h = 5.3, 1.75
        for i, (label, color, big, note) in enumerate(tiles):
            x = 0.3 + i * (tile_w + gap)
            box(ax, x, tile_y, tile_w, tile_h, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
            if color is None:   # the split tile carries both series colors
                box(ax, x + 0.3, tile_y + tile_h - 0.3, 0.3, 0.07, radius=0.035, facecolor=BLUE, edgecolor="none")
                box(ax, x + 0.65, tile_y + tile_h - 0.3, 0.15, 0.07, radius=0.035, facecolor=ORANGE, edgecolor="none")
            else:
                box(ax, x + 0.3, tile_y + tile_h - 0.3, 0.5, 0.07, radius=0.035, facecolor=color, edgecolor="none")
            ax.text(x + 0.3, tile_y + tile_h - 0.5, label, fontsize=12.5, color=INK_2, va="top")
            ax.text(x + 0.3, tile_y + 0.7, big, fontsize=36, fontweight="bold", color=INK, va="center")
            ax.text(x + 0.3, tile_y + 0.28, note, fontsize=10, color=INK_2, va="center")

        # ---- students per track, split into training and testing ---------------------
        card_y, card_h = 0.3, 4.7
        box(ax, 0.3, card_y, width - 0.6, card_h, facecolor=SURFACE, edgecolor=BORDER, linewidth=1)
        ax.text(0.6, card_y + card_h - 0.4, f"Four IT tracks, {usable} students", fontsize=12.5,
                fontweight="bold", color=INK, va="center")
        legend_x = 7.2
        for label, color in (("Training", BLUE), ("Testing", ORANGE)):
            box(ax, legend_x, card_y + card_h - 0.49, 0.18, 0.18, radius=0.04, facecolor=color, edgecolor="none")
            ax.text(legend_x + 0.28, card_y + card_h - 0.4, label, fontsize=10, color=INK_2, va="center")
            legend_x += 1.2

        baseline_x, max_len = 3.2, 4.4                   # bars start here; the longest bar is max_len inches
        scale = max_len / balance.iloc[0]
        top_row, pitch, bar_h, seam = card_y + card_h - 1.2, 0.62, 0.3, 0.025
        ax.plot([baseline_x, baseline_x], [top_row + 0.25, top_row - pitch * (len(balance) - 1) - 0.25],
                color=BORDER, linewidth=1, solid_capstyle="butt")
        for i, track in enumerate(balance.index):
            y = top_row - i * pitch
            split = baseline_x + train[track] * scale
            end = baseline_x + balance[track] * scale
            ax.text(0.6, y, track, fontsize=11.5, color=INK, va="center")
            # training: square at the baseline; testing: rounded tip, square where it meets training
            ax.add_patch(Rectangle((baseline_x, y - bar_h / 2), split - baseline_x - seam, bar_h,
                                   facecolor=BLUE, edgecolor="none"))
            box(ax, split + seam, y - bar_h / 2, end - split - seam, bar_h, radius=0.05,
                facecolor=ORANGE, edgecolor="none")
            ax.add_patch(Rectangle((split + seam, y - bar_h / 2), 0.1, bar_h, facecolor=ORANGE, edgecolor="none"))
            # the bold numbers inside the bar are the split; the plain number at the tip is the whole track
            ax.text((baseline_x + split) / 2, y, f"{train[track]}", fontsize=11.5, fontweight="bold",
                    color="white", ha="center", va="center")
            ax.text((split + end) / 2, y, f"{test[track]}", fontsize=11.5, fontweight="bold",
                    color=INK, ha="center", va="center")
            ax.text(end + 0.14, y, f"{balance[track]} total", fontsize=10, color=INK_2, va="center")

        # what the colors add up to, so the 257 in the track totals is not read as "all used for training"
        ax.plot([0.6, width - 0.6], [card_y + 1.2, card_y + 1.2], color=BORDER, linewidth=1, solid_capstyle="butt")
        ax.text(0.6, card_y + 0.92, f"{n_train} training + {n_test} testing = {usable} usable responses",
                fontsize=12.5, fontweight="bold", color=INK, va="center")
        ax.text(0.6, card_y + 0.6, f"About {n_test / usable:.0%} of each track is held out for testing, "
                "picked at random within the track.", fontsize=10, color=INK_2, va="center")
        ax.text(0.6, card_y + 0.3, f"Training and tuning use only the {n_train} blue responses; "
                f"the {n_test} orange ones stay hidden for the final exam.", fontsize=10, color=INK_2, va="center")

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, dpi=200, facecolor="white")
        plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
