"""Step 1: load the survey, clean it, map majors to tracks and split train/test.

Owner: Sonika. Every later step starts from what this file returns.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline import config


def load_responses(path):
    """Read the spreadsheet and rename the columns to q1..q19.

    The timestamp is dropped because it has no information (the sheet was re-imported).
    Columns are renamed by position because the real headers are long sentences.
    """
    df = pd.read_excel(path)
    df.columns = ["timestamp"] + [f"q{i}" for i in range(1, 20)]
    return df.drop(columns="timestamp")


def clean_responses(df, verbose=False):
    """Keep only rows that are complete and valid.

    - remove stray spaces from text answers
    - ratings must be whole numbers from 1 to 5 (4.0 is ok, 4.5 and 6 are not)
    - drop any row with a blank answer

    With verbose=True it prints how many rows each rule removed.
    """
    out = df.copy()
    for col in config.SCENARIO_COLS + [config.LABEL_COL]:
        out[col] = out[col].astype("string").str.strip().replace("", pd.NA)
    for col in config.RATING_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    rows_read = len(out)
    out = out.dropna(subset=config.QUESTION_COLS + [config.LABEL_COL])
    dropped_missing = rows_read - len(out)

    rows_before_ratings = len(out)
    out = out[out[config.RATING_COLS].isin([1, 2, 3, 4, 5]).all(axis=1)]
    dropped_ratings = rows_before_ratings - len(out)

    out[config.RATING_COLS] = out[config.RATING_COLS].astype("int64")
    for col in config.SCENARIO_COLS + [config.LABEL_COL]:
        out[col] = out[col].astype(str)

    if verbose:
        print(
            f"Cleaning: {rows_read} rows read, {dropped_missing} dropped for missing answers, "
            f"{dropped_ratings} dropped for ratings that are not whole numbers from 1 to 5, "
            f"{len(out)} kept."
        )
    return out


def map_to_tracks(df):
    """Add a track column. CS and ICT students are dropped because they have no single track."""
    out = df.copy()
    out["track"] = out[config.LABEL_COL].map(config.MAJOR_TO_TRACK)
    return out.dropna(subset=["track"])


def split_train_test(df):
    """Split into train and test, with the same track proportions in both.

    Returns X_train, X_test, y_train, y_test. X has only the 18 questions.
    """
    X = df[config.QUESTION_COLS]
    y = df["track"]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED
    )
