import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import SEED
from .preprocess import TOKEN_PATTERN

# Only linear models are deployed, because their decisions can be explained.
DEPLOYABLE = ("logreg", "linear_svm")


def make_features(min_df=2):
    return FeatureUnion([
        ("word", TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2),
                                 min_df=min_df, max_features=80_000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                 min_df=min_df, max_features=100_000, sublinear_tf=True)),
    ])


def make_models(min_df=2):
    classifiers = {
        "majority": DummyClassifier(strategy="prior"),
        "complement_nb": ComplementNB(),
        "logreg": LogisticRegression(C=5, class_weight="balanced", max_iter=2000,
                                     solver="liblinear", random_state=SEED),
        "linear_svm": LinearSVC(C=1, class_weight="balanced", random_state=SEED),
    }
    return {name: Pipeline([("features", make_features(min_df)), ("clf", clf)])
            for name, clf in classifiers.items()}


def fake_scores(pipeline, texts):
    """Higher means more likely fake, always between 0 and 1."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(texts)[:, 1]
    return 1 / (1 + np.exp(-pipeline.decision_function(texts)))


def explain(pipeline, text, top_k=8):
    """Words and phrases that pushed this article towards fake or authentic."""
    word = dict(pipeline.named_steps["features"].transformer_list)["word"]
    vec = word.transform([text]).tocoo()
    coef = pipeline.named_steps["clf"].coef_[0][: len(word.vocabulary_)]
    names = word.get_feature_names_out()
    items = [(names[j], float(v * coef[j])) for j, v in zip(vec.col, vec.data)]
    fake = sorted((i for i in items if i[1] > 0), key=lambda i: -i[1])[:top_k]
    real = sorted((i for i in items if i[1] < 0), key=lambda i: i[1])[:top_k]
    return {"towards_fake": fake, "towards_authentic": real}
