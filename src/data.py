from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .config import AUTHENTIC_FILE, DATA_DIR, FAKE_FILE, SEED
from .preprocess import join_article


def load_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Return columns text, domain, y (1 = fake)."""
    frames = []
    for name, y in ((AUTHENTIC_FILE, 0), (FAKE_FILE, 1)):
        path = Path(data_dir) / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run scripts/download_data.sh")
        df = pd.read_csv(path).fillna("")
        frames.append(pd.DataFrame({
            "text": [join_article(h, c) for h, c in zip(df["headline"], df["content"])],
            "domain": df["domain"].astype(str).str.lower().str.strip(),
            "y": y,
        }))
    data = pd.concat(frames, ignore_index=True)
    data = data[data["text"] != ""].drop_duplicates(subset="text")
    return data.reset_index(drop=True)


def random_split(data):
    """Stratified 70/15/15 split."""
    train, rest = train_test_split(data, test_size=0.30, stratify=data["y"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["y"], random_state=SEED)
    return train, val, test


def domain_split(data, n_splits=5):
    """Hold out whole publishers, so the model cannot rely on a site's style."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, te in cv.split(data["text"], data["y"], groups=data["domain"]):
        yield data.iloc[tr], data.iloc[te]
