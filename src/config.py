from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORT_DIR = ROOT / "reports"
AUTHENTIC_FILE = "Authentic-48K.csv"
FAKE_FILE = "Fake-1K.csv"
SEED = 42
