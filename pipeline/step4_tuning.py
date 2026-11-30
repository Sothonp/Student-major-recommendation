"""Step 4: tuning. Find the best settings for each model.

Owner: Thailong. Tuning means trying many combinations of a model's settings and keeping
the one with the best average macro F1 over 5-fold cross-validation (grid search).
Only the training students are used here. The test students are never touched.
"""
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from pipeline import config


def tune_candidates(candidates, X_train, y_train, param_grids=None):

    grids = config.PARAM_GRIDS if param_grids is None else param_grids
    folds = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)

    results = {}
    for name, pipeline in candidates.items():
        search = GridSearchCV(pipeline, grids[name], scoring="f1_macro", cv=folds)
        search.fit(X_train, y_train)   # refit=True: the best settings are refit on all training rows
        results[name] = {
            "estimator": search.best_estimator_,
            "best_params": search.best_params_,
            "cv_macro_f1": float(search.best_score_),
        }
    return results
