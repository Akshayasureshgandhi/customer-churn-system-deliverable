"""
Loads the trained model, feature list, and metadata ONCE at API startup.
Every request reuses these in-memory objects instead of reloading from disk.
"""
import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


class ModelRegistry:
    def __init__(self):
        self.model = None
        self.feature_list = None
        self.metadata = None
        self.explainer = None

    def load(self):
        self.model = joblib.load(MODELS_DIR / "final_model.pkl")
        self.feature_list = json.loads((MODELS_DIR / "feature_list.json").read_text())
        self.metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text())
        import shap
        self.explainer = shap.TreeExplainer(self.model)
        return self


registry = ModelRegistry()
