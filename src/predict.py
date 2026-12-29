import joblib

from .config import MODEL_PATH
from .model import explain, fake_scores
from .preprocess import join_article


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def predict(bundle, headline: str, content: str = ""):
    text = join_article(headline, content)
    if not text:
        raise ValueError("Headline or content is required")
    score = float(fake_scores(bundle["pipeline"], [text])[0])
    return {
        "label": "fake" if score >= bundle["threshold"] else "authentic",
        "fake_score": score,
        "threshold": bundle["threshold"],
        "explanation": explain(bundle["pipeline"], text),
    }
