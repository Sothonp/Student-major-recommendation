"""Step 3: create the models (not tuned yet).

Owner: Sothon. Each model is a scikit-learn Pipeline: the step 2 preprocessing ("prep"),
then the classifier ("clf"). The tuning grids in config use the clf__ prefix.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from pipeline import config
from pipeline.step2_features import build_preprocessor


def build_candidates(feature_set="all"):
    """Return the baseline and the 3 untuned models.

    - Baseline: always predicts the most common track (the score the models must beat)
    - Logistic Regression and Random Forest use balanced class weights, so the small
    Cybersecurity group is not ignored. KNN has no class weights.

    feature_set chooses which question groups are used (see step 2). The ablation in
    step 6 uses the other groups.
    """
    classifiers = {
        # "prior" also predicts the most common track, but gives each track's share as a
        # probability, so the baseline's top-2 means the two most common tracks
        "Baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "KNN": KNeighborsClassifier(),
        "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=config.SEED),
    }
    return {
        name: Pipeline([("prep", build_preprocessor(feature_set)), ("clf", clf)])
        for name, clf in classifiers.items()
    }
