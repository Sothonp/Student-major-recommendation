# AUPP IT Track Recommender

A machine-learning project (ITM-360, Group 7, American University of Phnom Penh) that suggests the
2 IT tracks that fit an AUPP student best (Software Development, Data Science / AI, Cybersecurity,
Networking) from their interests, and explains why.

It is trained on a Google Form survey of 257 AUPP IT students. Three models and a baseline are compared with
stratified 5-fold cross-validation; the winner is evaluated once on 52 hidden students
(86.5% accuracy, 85.2% macro F1, 90.4% top-2 accuracy) and served by a small Flask web app with
SHAP-based reasons.

## Run it

You need Python 3.14 (the versions in `requirements.txt` are pinned for it) and the survey spreadsheet.
The spreadsheet holds student answers, so it is not in this repository: ask the team for it and put it at
`data/Student Major Recommendation (Responses).xlsx`. The `models/` folder is also not in the repository;
step 5 creates it.

**Windows**

```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m pipeline.step5_train       # tune, compare, pick the winner, save models
.venv\Scripts\python -m pipeline.step6_evaluate    # final exam + ablation
.venv\Scripts\python -m pipeline.step7_analysis    # correlation, importance, figures
.venv\Scripts\python graphs\make_all.py            # redraw every result graph into graphs\result
.venv\Scripts\python app\app.py                    # web app: http://127.0.0.1:5000
.venv\Scripts\python -m pytest                     # automatic checks
```

**Mac / Linux** (the folder is `bin`, not `Scripts`, and paths use `/`)

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m pipeline.step5_train       # tune, compare, pick the winner, save models
python -m pipeline.step6_evaluate    # final exam + ablation
python -m pipeline.step7_analysis    # correlation, importance, figures
python graphs/make_all.py            # redraw every result graph into graphs/result
python app/app.py                    # web app: http://127.0.0.1:5000
python -m pytest                     # automatic checks
```

Run every command from the project folder. Never copy a `.venv` folder to another laptop; make a new one there.
To skip training on another laptop, copy the whole project folder (without `.venv`), including `data/` and `models/`,
then create the environment as above and start the web app.

## Folders

| Folder | Contents |
|---|---|
| `pipeline/` | `config.py` and `step1_…` to `step8_…`, one file per step |
| `app/` | Flask web app |
| `tests/` | automatic checks (fake data only) |
| `results/` | result tables (CSV) and figures |
| `graphs/` | scripts that draw the result graphs for the slides and report; the pictures are saved in `graphs/result/` |
| `docs/` | design spec, one walkthrough per file, metrics guide, Q&A sheet, git guide |
| `report/` | report and slides drafts |

Start with `docs/01_overview_and_how_to_run.md`, then `docs/13_code_tour.md` to understand how the code fits together.
