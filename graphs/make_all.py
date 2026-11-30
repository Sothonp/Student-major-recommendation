"""Draw every result graph and save them all in graphs/result/.

Run from the project folder:  .venv/Scripts/python graphs/make_all.py
(Mac / Linux: python graphs/make_all.py)

The graphs read the files in results/ and the settings in pipeline/config.py, so run steps 5, 6 and 7
first. Run this again whenever the results change, and every picture in graphs/result/ is redrawn.

Slide pictures (one script each):  make_slide4_figure.py, make_slide6_figure.py, make_slide9_figure.py,
make_slide10_figure.py, make_slide11_figure.py
Report charts (from pipeline/step7_analysis.py): class_balance, model_comparison, confusion_matrix,
correlation_heatmap, feature_importance, ablation, per_track_scores
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))   # so the make_slide*.py files can import each other
sys.path.insert(0, str(ROOT))   # so the pipeline package can be imported

import make_slide4_figure       # noqa: E402  (these need the paths above)
import make_slide6_figure       # noqa: E402
import make_slide9_figure       # noqa: E402
import make_slide10_figure      # noqa: E402
import make_slide11_figure      # noqa: E402
from pipeline.step7_analysis import plot_results   # noqa: E402

OUT_DIR = HERE / "result"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for script in (make_slide4_figure, make_slide6_figure, make_slide9_figure,
                   make_slide10_figure, make_slide11_figure):
        script.main()
    for path in plot_results(OUT_DIR):
        print("saved", path)


if __name__ == "__main__":
    main()
