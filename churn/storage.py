from pathlib import Path
import joblib
import sklearn
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1] / "models"
VERSION = 1

def model_path(key):
    if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid dataset fingerprint")
    return ROOT / (key + ".joblib")

def save_model(key, trained):
    ROOT.mkdir(exist_ok=True)
    path=model_path(key)
    payload={"version":VERSION,"sklearn":sklearn.__version__,"dataset":key,"saved_at":datetime.now(timezone.utc).isoformat(),"trained":trained}
    with NamedTemporaryFile(dir=ROOT,suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
    try:
        joblib.dump(payload,tmp,compress=3)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def load_model(key):
    path=model_path(key)
    if not path.exists():
        return None
    # Only load locally generated trusted artifacts; never accept uploaded pickle files.
    payload=joblib.load(path)
    if payload["version"]!=VERSION or payload["sklearn"]!=sklearn.__version__ or payload["dataset"]!=key:
        return None
    return payload["trained"]

def delete_model(key):
    model_path(key).unlink(missing_ok=True)
