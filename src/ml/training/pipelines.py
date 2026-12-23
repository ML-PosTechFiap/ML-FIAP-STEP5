"""Candidate models: scikit-learn pipelines over the cleaned ticket text.

The pipelines read a DataFrame column (`clean_text`) through a ColumnTransformer, so the same model works with
plain scikit-learn, the API and MLflow's pyfunc (which always passes a DataFrame). Every candidate exposes
predict_proba, so the API can return a confidence for any of them.

Hyperparameters come from the cross-validation search in src/ml/training/tune.py (3 folds, training split only):
LinearSVC C=2 0.493, LogisticRegression C=30 0.484, SGD alpha=2e-4 0.473 (CV F1 macro); character n-grams did not
help (0.468).

The embedding candidates use the same local model as the RAG (src.config.EMBEDDING_MODEL, no network at run time).
The RBF SVM on the embeddings was tuned the same way (3 folds, training split only, `python -m src.ml.training.tune`):
gamma=2, C=10 0.571 (C=30 the same; gamma=1 0.554, gamma=4 0.556, gamma=8 0.444). The embeddings with a linear model
stay weak (about 0.27 F1 macro on the test split): the queues are told apart by words, not by overall meaning.
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

from src.ml.training.embeddings import SentenceEmbedder

TEXT_COLUMN = "clean_text"
TFIDF_PARAMS = {"ngram_range": (1, 2), "min_df": 2, "max_df": 0.9, "sublinear_tf": True, "max_features": 50_000}


def text_features() -> ColumnTransformer:
    return ColumnTransformer([("tfidf", TfidfVectorizer(**TFIDF_PARAMS), TEXT_COLUMN)])


def embedding_features() -> ColumnTransformer:
    return ColumnTransformer([("embedding", SentenceEmbedder(), [TEXT_COLUMN])])


def combined_features() -> ColumnTransformer:
    """TF-IDF (sparse) and the sentence embedding (dense, 384 numbers) side by side."""
    return ColumnTransformer(
        [("tfidf", TfidfVectorizer(**TFIDF_PARAMS), TEXT_COLUMN), ("embedding", SentenceEmbedder(), [TEXT_COLUMN])]
    )


def make_pipeline(classifier, features=None) -> Pipeline:
    return Pipeline([("features", features if features is not None else text_features()), ("clf", classifier)])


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
        "embedding_logreg": make_pipeline(
            LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced"), embedding_features()
        ),
        "embedding_tfidf_logreg": make_pipeline(
            LogisticRegression(C=30.0, max_iter=3000, class_weight="balanced"), combined_features()
        ),
        "embedding_svc_rbf": make_pipeline(
            CalibratedClassifierCV(
                SVC(C=10.0, gamma=2.0, class_weight="balanced", random_state=seed),
                cv=3,
                method="sigmoid",
                ensemble=False,
            ),
            embedding_features(),
        ),
    }
