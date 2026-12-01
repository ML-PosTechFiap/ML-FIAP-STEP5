"""Candidate models: scikit-learn pipelines over the cleaned ticket text.

The pipelines read a DataFrame column (`clean_text`) through a ColumnTransformer, so the same model works with
plain scikit-learn, the API and MLflow's pyfunc (which always passes a DataFrame). Every candidate exposes
predict_proba, so the API can return a confidence for any of them.

Hyperparameters come from the cross-validation search in src/ml/training/tune.py (3 folds, training split only):
LinearSVC C=2 0.493, LogisticRegression C=30 0.484, SGD alpha=2e-4 0.473 (CV F1 macro); character n-grams did not
help (0.468).
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

TEXT_COLUMN = "clean_text"
TFIDF_PARAMS = {"ngram_range": (1, 2), "min_df": 2, "max_df": 0.9, "sublinear_tf": True, "max_features": 50_000}


def text_features() -> ColumnTransformer:
    return ColumnTransformer([("tfidf", TfidfVectorizer(**TFIDF_PARAMS), TEXT_COLUMN)])


def make_pipeline(classifier) -> Pipeline:
    return Pipeline([("features", text_features()), ("clf", classifier)])


def candidate_pipelines(seed: int) -> dict[str, Pipeline]:
    return {
        "tfidf_logreg": make_pipeline(LogisticRegression(C=30.0, max_iter=3000, class_weight="balanced")),
        "tfidf_linearsvc": make_pipeline(
            CalibratedClassifierCV(LinearSVC(C=2.0, class_weight="balanced", random_state=seed), cv=3, method="sigmoid")
        ),
        "tfidf_complementnb": make_pipeline(ComplementNB(alpha=0.3)),
        "tfidf_sgd_modhuber": make_pipeline(
            SGDClassifier(loss="modified_huber", alpha=2e-4, class_weight="balanced", max_iter=50, random_state=seed)
        ),
    }
