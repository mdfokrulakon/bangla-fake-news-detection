from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer

from api.main import app, get_bundle
from src.model import make_models
from src.preprocess import TOKEN_PATTERN, clean_text

TEXTS = ["সরকার বাজেট ঘোষণা করেছে"] * 6 + ["অবিশ্বাস্য ভাইরাল শেয়ার করুন"] * 6
LABELS = [0] * 6 + [1] * 6


def test_clean_text():
    assert clean_text("<b>খবর</b>  http://x.com ") == "খবর"
    assert clean_text(None) == ""


def test_bangla_words_stay_whole():
    tokens = TfidfVectorizer(token_pattern=TOKEN_PATTERN).build_tokenizer()("বাংলাদেশ সরকার।")
    assert tokens == ["বাংলাদেশ", "সরকার"]


def test_api_predict():
    pipeline = make_models(min_df=1)["logreg"].fit(TEXTS, LABELS)
    app.dependency_overrides[get_bundle] = lambda: {"pipeline": pipeline, "threshold": 0.5}
    client = TestClient(app)
    res = client.post("/predict", json={"headline": "অবিশ্বাস্য ভাইরাল"})
    assert res.status_code == 200 and res.json()["label"] == "fake"
    assert client.post("/predict", json={}).status_code == 422
    app.dependency_overrides.clear()
