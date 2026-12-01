"""Hyperparameter search by cross-validation on the training split only (the test split stays unseen).

Usage: uv run python -m src.ml.training.tune
Each configuration is a nested MLflow run under one parent run, with the CV F1 macro (mean and std).
"""

import mlflow
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.svm import LinearSVC

from src.config import SEED, TEST_SIZE
from src.ml.preprocessing.dataset import load_processed
from src.ml.training.pipelines import TEXT_COLUMN, make_pipeline
from src.ml.training.train import setup_mlflow

GRID = {
    "logreg_C": (lambda value: LogisticRegression(C=value, max_iter=3000, class_weight="balanced"), [3, 10, 30]),
    "linearsvc_C": (lambda value: LinearSVC(C=value, class_weight="balanced", random_state=SEED), [0.5, 2]),
    "sgd_alpha": (
        lambda value: SGDClassifier(loss="modified_huber", alpha=value, class_weight="balanced", random_state=SEED),
        [1e-5, 5e-5, 2e-4],
    ),
}


def main() -> None:
    data = load_processed()
    x_train, _, y_train, _ = train_test_split(
        data[[TEXT_COLUMN]], data["label"], test_size=TEST_SIZE, stratify=data["label"], random_state=SEED
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    experiment_id = setup_mlflow()
    with mlflow.start_run(experiment_id=experiment_id, run_name="cv-search") as parent:
        mlflow.set_tag("stage", "tuning")
        for param, (build, values) in GRID.items():
            for value in values:
                with mlflow.start_run(experiment_id=experiment_id, run_name=f"{param}={value}", nested=True):
                    scores = cross_val_score(
                        make_pipeline(build(value)), x_train, y_train, cv=folds, scoring="f1_macro", n_jobs=3
                    )
                    mlflow.log_params({"search_param": param, "value": value, "cv_folds": 3})
                    mlflow.log_metrics({"cv_f1_macro_mean": scores.mean(), "cv_f1_macro_std": scores.std()})
                    print(f"{param}={value}: cv f1_macro {scores.mean():.4f} ± {scores.std():.4f}", flush=True)
        print(f"Busca registrada no MLflow (run {parent.info.run_id})")


if __name__ == "__main__":
    main()
