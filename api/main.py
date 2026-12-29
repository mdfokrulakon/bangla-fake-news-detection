from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODEL_PATH
from src.predict import load_model, predict

app = FastAPI(title="Sotyo Jachai API", version="1.0.0")


class Article(BaseModel):
    headline: str = Field("", max_length=500)
    content: str = Field("", max_length=50_000)


@lru_cache
def get_bundle():
    if not MODEL_PATH.exists():
        raise HTTPException(503, "Model not trained")
    return load_model()


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.post("/predict")
def predict_article(article: Article, bundle=Depends(get_bundle)):
    try:
        return predict(bundle, article.headline, article.content)
    except ValueError as e:
        raise HTTPException(422, str(e))
