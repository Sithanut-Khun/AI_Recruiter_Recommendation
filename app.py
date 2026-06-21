import os

# -----------------------------------------------------------------------------
# Runtime safety settings - must be set before TensorFlow / Torch imports
# -----------------------------------------------------------------------------
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Uncomment only if you want more deterministic CPU results from TensorFlow.
# os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge

# Patch for Streamlit + PyTorch watcher issue. This avoids the common
# torch.classes.__path__ warning/disconnect on some Windows Streamlit setups.
try:
    import torch  # noqa: F401

    torch.classes.__path__ = []  # type: ignore[attr-defined]
except Exception:
    pass

# -----------------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Recruitment Recommender",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Design tokens
# -----------------------------------------------------------------------------
BG_PAGE = "#07111F"
BG_CARD = "#0E1A2B"
BG_INPUT = "#111D31"
BORDER = "#21324D"
BORDER_MED = "#334867"

TEXT_H = "#F8FAFC"
TEXT_BODY = "#D7DEE8"
TEXT_MUTED = "#94A3B8"

ACCENT = "#00833E"
ACCENT_LT = "rgba(0, 131, 62, 0.18)"

GOLD = "#22C55E"
GOLD_BG = "rgba(34, 197, 94, 0.14)"
SILVER = "#38BDF8"
SILVER_BG = "rgba(56, 189, 248, 0.13)"
BRONZE = "#A78BFA"
BRONZE_BG = "rgba(167, 139, 250, 0.13)"

C_RANK1 = "#00C875"
C_RANK2 = "#38BDF8"
C_RANK3 = "#A78BFA"
C_REST = "#243653"
C_POS = "#22C55E"
C_NEG = "#EF4444"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
RADIUS = "12px"
RADIUS_LG = "18px"

# -----------------------------------------------------------------------------
# CSS
# -----------------------------------------------------------------------------
CSS_TEMPLATE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {{
    font-family: {FONT};
    background-color: {BG_PAGE};
    color: {TEXT_BODY};
}}

.stApp {{
    background:
        radial-gradient(circle at 8% 5%, rgba(0, 131, 62, 0.25), transparent 30%),
        radial-gradient(circle at 82% 12%, rgba(56, 189, 248, 0.16), transparent 28%),
        linear-gradient(135deg, #07111F 0%, #0A1526 48%, #081B16 100%) !important;
}}

[data-testid="stHeader"] {{ background: transparent !important; }}
.block-container {{ padding-top: 1.2rem !important; }}

.app-header {{
    position: relative;
    overflow: hidden;
    padding: 1.8rem 1.8rem 1.6rem 1.8rem;
    border: 1px solid {BORDER};
    border-radius: 26px;
    margin-bottom: 1.5rem;
    background:
        radial-gradient(circle at 8% 20%, rgba(0, 200, 117, 0.28), transparent 28%),
        radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.20), transparent 30%),
        linear-gradient(135deg, rgba(14, 26, 43, 0.96), rgba(7, 17, 31, 0.92));
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255,255,255,0.05);
    backdrop-filter: blur(12px);
}}
.app-header::before {{
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(148, 163, 184, 0.05) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.05) 1px, transparent 1px);
    background-size: 28px 28px;
    opacity: 0.45;
    pointer-events: none;
}}
.app-header-inner {{
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
}}
.app-badge {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: linear-gradient(135deg, rgba(0, 131, 62, 0.24), rgba(56, 189, 248, 0.10));
    color: #DFFFEA;
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    padding: 11px 18px;
    border-radius: 18px;
    margin-bottom: 0.75rem;
    border: 1px solid rgba(124, 255, 178, 0.28);
    box-shadow: 0 0 28px rgba(0, 200, 117, 0.22);
    line-height: 1.2;
}}
.app-badge-icon {{
    width: 34px;
    height: 34px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(0, 200, 117, 0.18);
    border: 1px solid rgba(124, 255, 178, 0.28);
    font-size: 18px;
}}
.app-subtitle {{
    font-size: 14px;
    font-weight: 400;
    color: {TEXT_MUTED};
    margin: 0;
    max-width: 720px;
    line-height: 1.6;
}}
.header-stats {{ display: flex; gap: 0.65rem; flex-wrap: wrap; justify-content: flex-end; }}
.header-chip {{
    min-width: 120px;
    padding: 0.75rem 0.9rem;
    border-radius: 16px;
    background: rgba(17, 29, 49, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.18);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
}}
.header-chip-label {{
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: {TEXT_MUTED};
    margin-bottom: 0.25rem;
}}
.header-chip-value {{ font-size: 13px; font-weight: 700; color: #7CFFB2; }}

.sec-label {{
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {TEXT_MUTED};
    margin: 0 0 0.75rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {BORDER};
    border-image: linear-gradient(90deg, rgba(0,131,62,0.8), rgba(56,189,248,0.18), transparent) 1;
}}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {{
    background-color: {BG_INPUT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: {RADIUS} !important;
    color: {TEXT_BODY} !important;
    font-family: {FONT} !important;
    font-size: 14px !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.03) !important;
}}
div[data-baseweb="select"] > div:hover {{ border-color: {ACCENT} !important; }}
input[type="number"] {{ font-size: 14px !important; color: {TEXT_BODY} !important; background: transparent !important; }}
label[data-testid="stWidgetLabel"] p {{
    color: {TEXT_BODY} !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    font-family: {FONT} !important;
}}

.stFormSubmitButton > button,
.stButton > button {{
    background: linear-gradient(135deg, {ACCENT}, #00A85A) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: {RADIUS} !important;
    font-family: {FONT} !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    padding: 0.55rem 1.25rem !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 10px 28px rgba(0, 131, 62, 0.28) !important;
}}
.stFormSubmitButton > button:hover,
.stButton > button:hover {{
    background: #00A85A !important;
    box-shadow: 0 12px 34px rgba(0, 168, 90, 0.35) !important;
}}

.rank-card {{
    background: linear-gradient(135deg, rgba(14,26,43,0.96), rgba(17,29,49,0.88));
    border: 1px solid {BORDER};
    border-radius: {RADIUS_LG};
    padding: 1.1rem 1.2rem 1rem 1.2rem;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 1rem;
    box-shadow: 0 14px 34px rgba(0,0,0,0.18), inset 0 1px 0 rgba(255,255,255,0.035);
}}
.rank-pill {{
    flex-shrink: 0;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 700;
    font-family: {FONT};
}}
.rp-1 {{ background: {GOLD_BG}; color: {GOLD}; border: 1.5px solid rgba(34,197,94,0.45); }}
.rp-2 {{ background: {SILVER_BG}; color: {SILVER}; border: 1.5px solid rgba(56,189,248,0.42); }}
.rp-3 {{ background: {BRONZE_BG}; color: {BRONZE}; border: 1.5px solid rgba(167,139,250,0.42); }}
.rank-info {{ flex: 1; min-width: 0; }}
.rank-name {{
    font-size: 14px;
    font-weight: 700;
    color: {TEXT_H};
    margin: 0 0 6px 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-family: {FONT};
}}
.prob-track {{ background: {BG_INPUT}; border-radius: 4px; height: 5px; overflow: hidden; }}
.prob-fill-1 {{ height: 100%; background: {GOLD}; border-radius: 4px; }}
.prob-fill-2 {{ height: 100%; background: {SILVER}; border-radius: 4px; }}
.prob-fill-3 {{ height: 100%; background: {BRONZE}; border-radius: 4px; }}
.rank-pct {{
    flex-shrink: 0;
    font-size: 18px;
    font-weight: 700;
    color: {TEXT_H};
    font-family: {FONT};
    letter-spacing: -0.01em;
}}

.empty-state {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 5rem 2rem;
    text-align: center;
}}
.empty-icon {{ font-size: 2.5rem; margin-bottom: 1rem; }}
.empty-text {{ font-size: 14px; color: {TEXT_MUTED}; font-family: {FONT}; line-height: 1.6; }}

[data-testid="stExpander"] {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: {RADIUS_LG} !important;
    box-shadow: 0 14px 34px rgba(0,0,0,0.16) !important;
}}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: 14px !important; overflow: hidden !important; }}
div[role="listbox"] {{ background-color: #0E1A2B !important; border: 1px solid #21324D !important; }}
div[role="option"] {{ color: #D7DEE8 !important; }}

@media (max-width: 900px) {{
    .app-header-inner {{ flex-direction: column; align-items: flex-start; }}
    .header-stats {{ justify-content: flex-start; }}
    .app-badge {{ font-size: 1.25rem; }}
}}
</style>
"""

st.markdown(
    CSS_TEMPLATE.format(
        FONT=FONT,
        BG_PAGE=BG_PAGE,
        TEXT_BODY=TEXT_BODY,
        TEXT_MUTED=TEXT_MUTED,
        BG_INPUT=BG_INPUT,
        TEXT_H=TEXT_H,
        ACCENT=ACCENT,
        BORDER=BORDER,
        BG_CARD=BG_CARD,
        RADIUS=RADIUS,
        RADIUS_LG=RADIUS_LG,
        GOLD_BG=GOLD_BG,
        GOLD=GOLD,
        SILVER_BG=SILVER_BG,
        SILVER=SILVER,
        BRONZE_BG=BRONZE_BG,
        BRONZE=BRONZE,
    ),
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Registry and file paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_ROOT = BASE_DIR / "models"

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "Decision Tree": {
        "key": "Decision_Tree",
        "group": "Machine Learning",
        "kind": "ml",
        "folder": MODEL_ROOT / "Machine_Learning" / "Decision_Tree",
    },
    "LightGBM": {
        "key": "LightGBM",
        "group": "Machine Learning",
        "kind": "ml",
        "folder": MODEL_ROOT / "Machine_Learning" / "LightGBM",
    },
    "Logistic Regression": {
        "key": "Logistic_Regression",
        "group": "Machine Learning",
        "kind": "ml",
        "folder": MODEL_ROOT / "Machine_Learning" / "Logistic_Regression",
    },
    "Random Forest": {
        "key": "Random_Forest",
        "group": "Machine Learning",
        "kind": "ml",
        "folder": MODEL_ROOT / "Machine_Learning" / "Random_Forest",
    },
    "XGBoost": {
        "key": "XGBoost",
        "group": "Machine Learning",
        "kind": "ml",
        "folder": MODEL_ROOT / "Machine_Learning" / "XGBoost",
    },
    "MLP Optuna": {
        "key": "MLP_Optuna",
        "group": "Neural Network",
        "kind": "keras",
        "folder": MODEL_ROOT / "Neural_Network" / "MLP_Optuna",
    },
    "TabNet Optuna": {
        "key": "TabNet_Optuna",
        "group": "Neural Network",
        "kind": "tabnet",
        "folder": MODEL_ROOT / "Neural_Network" / "TabNet_Optuna",
    },
}

DEFAULT_CATEGORICAL_COLS = [
    "Business_Unit_Anon",
    "JobType_Anon",
    "JobLevel_Anon",
    "JobPriority",
    "job_group",
    "ReasonToRecruit_Anon",
]
DEFAULT_NUMERICAL_COLS = ["NumberOfOpening", "HireDuration", "TimeToFill"]

# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------
def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def safe_joblib_load(path: Path) -> Tuple[Any, Optional[str]]:
    if not path.exists():
        return None, f"Missing file: {path.name}"
    try:
        return joblib.load(path), None
    except Exception as exc:
        return None, f"Could not load {path.name}: {exc}"


def to_dense_array(x: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    elif isinstance(x, pd.DataFrame):
        x = x.to_numpy()
    arr = np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def normalize_probabilities(probs: Any) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    if arr.ndim == 2:
        arr = arr[0]
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    total = arr.sum()
    if np.isfinite(total) and total > 0:
        arr = arr / total
    return arr


def ensure_feature_names(feature_names: Any, n_features: int) -> List[str]:
    if feature_names is None:
        return [f"feature_{i}" for i in range(n_features)]
    names = list(feature_names)
    if len(names) < n_features:
        names += [f"feature_{i}" for i in range(len(names), n_features)]
    elif len(names) > n_features:
        names = names[:n_features]
    return [str(name) for name in names]


def sample_rows(array: np.ndarray, max_rows: int = 80, seed: int = 42) -> np.ndarray:
    arr = to_dense_array(array, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if len(arr) <= max_rows:
        return arr
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(arr), size=max_rows, replace=False)
    return arr[idx]


def get_options_for_column(input_options: Dict[str, Any], col: str) -> Optional[List[Any]]:
    """Robustly read category options from several possible JSON formats."""
    candidates: List[Any] = []
    if isinstance(input_options, dict):
        candidates.append(input_options.get(col))
        for parent_key in [
            "categorical_options",
            "categories",
            "category_options",
            "input_options",
            "options",
        ]:
            parent = input_options.get(parent_key)
            if isinstance(parent, dict):
                candidates.append(parent.get(col))

    for candidate in candidates:
        if isinstance(candidate, list):
            return candidate
        if isinstance(candidate, dict):
            for key in ["options", "values", "categories", "unique_values"]:
                values = candidate.get(key)
                if isinstance(values, list):
                    return values
    return None


def get_numeric_config(input_options: Dict[str, Any], col: str) -> Dict[str, Any]:
    default_cfg = {"min": 0, "max": 365, "default": 1, "step": 1}
    if col == "NumberOfOpening":
        default_cfg = {"min": 1, "max": 100, "default": 1, "step": 1}
    elif col == "HireDuration":
        default_cfg = {"min": 0, "max": 365, "default": 60, "step": 1}
    elif col == "TimeToFill":
        default_cfg = {"min": 0, "max": 365, "default": 45, "step": 1}

    candidates: List[Any] = []
    if isinstance(input_options, dict):
        candidates.append(input_options.get(col))
        for parent_key in ["numerical_options", "numeric_options", "numbers", "ranges"]:
            parent = input_options.get(parent_key)
            if isinstance(parent, dict):
                candidates.append(parent.get(col))

    for candidate in candidates:
        if isinstance(candidate, dict):
            cfg = default_cfg.copy()
            for out_key, possible_keys in {
                "min": ["min", "minimum", "min_value"],
                "max": ["max", "maximum", "max_value"],
                "default": ["default", "value", "mean", "median"],
                "step": ["step", "increment"],
            }.items():
                for key in possible_keys:
                    if key in candidate and candidate[key] is not None:
                        cfg[out_key] = float(candidate[key])
                        break
            return cfg
    return default_cfg


def build_raw_input_df(cat_vals: Dict[str, Any], num_vals: Dict[str, Any], metadata: Dict[str, Any]) -> pd.DataFrame:
    categorical_cols = metadata.get("categorical_cols", DEFAULT_CATEGORICAL_COLS)
    numerical_cols = metadata.get("numerical_cols", DEFAULT_NUMERICAL_COLS)
    row: Dict[str, Any] = {}
    for col in categorical_cols:
        row[col] = cat_vals.get(col)
    for col in numerical_cols:
        row[col] = num_vals.get(col)
    return pd.DataFrame([row])

# -----------------------------------------------------------------------------
# Loading shared artifacts and models
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_shared_artifacts() -> Tuple[Dict[str, Any], Dict[str, Any], Any, List[str]]:
    status: List[str] = []

    feature_metadata = load_json(MODEL_ROOT / "feature_metadata.json", {})
    if feature_metadata:
        status.append("✅ Loaded feature_metadata.json")
    else:
        status.append("⚠️ feature_metadata.json missing or unreadable; using default input columns")

    input_options = load_json(MODEL_ROOT / "input_options.json", {})
    if input_options:
        status.append("✅ Loaded input_options.json")
    else:
        status.append("⚠️ input_options.json missing or unreadable; some fields may use fallback inputs")

    label_encoder, err = safe_joblib_load(MODEL_ROOT / "label_encoder_target.pkl")
    if err:
        status.append(f"❌ {err}")
    else:
        status.append("✅ Loaded label_encoder_target.pkl")

    return feature_metadata, input_options, label_encoder, status


@st.cache_resource(show_spinner=False)
def load_all_models() -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    loaded: Dict[str, Dict[str, Any]] = {}
    status: List[str] = []

    for display_name, spec in MODEL_REGISTRY.items():
        key = spec["key"]
        folder: Path = spec["folder"]
        kind = spec["kind"]
        artifact: Dict[str, Any] = {
            "display_name": display_name,
            "key": key,
            "group": spec["group"],
            "kind": kind,
            "folder": folder,
            "pipeline": None,
            "model": None,
            "preprocessor": None,
            "feature_names": None,
            "shap_background": None,
            "lime_background": None,
            "metadata": None,
            "warnings": [],
        }

        if not folder.exists():
            status.append(f"⚠️ Skipped {display_name}: folder not found ({folder})")
            continue

        metadata = load_json(folder / f"{key}_metadata.json", {})
        artifact["metadata"] = metadata

        if kind == "ml":
            pipeline, err = safe_joblib_load(folder / f"{key}_pipeline.pkl")
            if err:
                status.append(f"❌ Skipped {display_name}: {err}")
                continue
            artifact["pipeline"] = pipeline

            model, err = safe_joblib_load(folder / f"{key}_model.pkl")
            if err:
                artifact["warnings"].append(err)
            else:
                artifact["model"] = model

            preprocessor, err = safe_joblib_load(folder / f"{key}_preprocessor.pkl")
            if err:
                # fallback to pipeline preprocessor when available
                try:
                    preprocessor = pipeline.named_steps.get("preprocessor")
                    if preprocessor is not None:
                        artifact["warnings"].append(
                            f"{err}; using preprocessor from pipeline instead"
                        )
                    else:
                        artifact["warnings"].append(err)
                except Exception:
                    artifact["warnings"].append(err)
            artifact["preprocessor"] = preprocessor

        elif kind == "keras":
            preprocessor, err = safe_joblib_load(folder / f"{key}_preprocessor.pkl")
            if err:
                status.append(f"❌ Skipped {display_name}: {err}")
                continue
            artifact["preprocessor"] = preprocessor

            model_path = folder / f"{key}_model.keras"
            if not model_path.exists():
                status.append(f"❌ Skipped {display_name}: Missing file {model_path.name}")
                continue
            try:
                from tensorflow import keras

                artifact["model"] = keras.models.load_model(model_path, compile=False)
            except Exception as exc:
                status.append(f"❌ Skipped {display_name}: could not load Keras model: {exc}")
                continue

        elif kind == "tabnet":
            preprocessor, err = safe_joblib_load(folder / f"{key}_preprocessor.pkl")
            if err:
                status.append(f"❌ Skipped {display_name}: {err}")
                continue
            artifact["preprocessor"] = preprocessor

            model_path = folder / f"{key}_model.zip"
            if not model_path.exists():
                status.append(f"❌ Skipped {display_name}: Missing file {model_path.name}")
                continue
            try:
                from pytorch_tabnet.tab_model import TabNetClassifier

                tabnet_model = TabNetClassifier()
                tabnet_model.load_model(str(model_path))
                artifact["model"] = tabnet_model
            except Exception as exc:
                status.append(f"❌ Skipped {display_name}: could not load TabNet model: {exc}")
                continue

        feature_names, err = safe_joblib_load(folder / f"{key}_feature_names.pkl")
        if err:
            artifact["warnings"].append(err)
        else:
            artifact["feature_names"] = feature_names

        shap_bg, err = safe_joblib_load(folder / f"{key}_shap_background.pkl")
        if err:
            artifact["warnings"].append(err)
        else:
            artifact["shap_background"] = shap_bg

        lime_bg, err = safe_joblib_load(folder / f"{key}_lime_background.pkl")
        if err:
            artifact["warnings"].append(err)
        else:
            artifact["lime_background"] = lime_bg

        loaded[display_name] = artifact
        if artifact["warnings"]:
            status.append(f"✅ Loaded {display_name} with explanation warnings")
        else:
            status.append(f"✅ Loaded {display_name}")

    return loaded, status

# -----------------------------------------------------------------------------
# Prediction helpers
# -----------------------------------------------------------------------------
def predict_proba_raw(artifact: Dict[str, Any], raw_df: pd.DataFrame) -> np.ndarray:
    kind = artifact["kind"]

    if kind == "ml":
        pipeline = artifact.get("pipeline")
        if pipeline is None:
            raise RuntimeError("ML pipeline is not loaded.")
        probs = pipeline.predict_proba(raw_df)
        return normalize_probabilities(probs)

    preprocessor = artifact.get("preprocessor")
    model = artifact.get("model")
    if preprocessor is None or model is None:
        raise RuntimeError("Model or preprocessor is not loaded.")

    x_processed = to_dense_array(preprocessor.transform(raw_df), dtype=np.float32)

    if kind == "keras":
        probs = model.predict(x_processed, verbose=0)
        return normalize_probabilities(probs)

    if kind == "tabnet":
        probs = model.predict_proba(x_processed)
        return normalize_probabilities(probs)

    raise RuntimeError(f"Unsupported model kind: {kind}")


def get_processed_input(artifact: Dict[str, Any], raw_df: pd.DataFrame) -> np.ndarray:
    preprocessor = artifact.get("preprocessor")
    if preprocessor is None:
        raise RuntimeError("Fitted preprocessor is missing for explanation.")
    return to_dense_array(preprocessor.transform(raw_df), dtype=np.float32)


def get_processed_predict_fn(artifact: Dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    kind = artifact["kind"]
    model = artifact.get("model")
    if model is None:
        raise RuntimeError("Model-only object is missing for explanation.")

    def predict_fn(x: np.ndarray) -> np.ndarray:
        x_arr = to_dense_array(x, dtype=np.float32)
        if kind == "keras":
            probs = model.predict(x_arr, verbose=0)
        else:
            probs = model.predict_proba(x_arr)
        probs = np.asarray(probs, dtype=float)
        if probs.ndim == 1:
            probs = probs.reshape(1, -1)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        probs = probs / row_sums
        return probs

    return predict_fn

# -----------------------------------------------------------------------------
# Runtime-safe explanation helpers
# -----------------------------------------------------------------------------
def compute_shap_style_contributions(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_processed: np.ndarray,
    background: np.ndarray,
    class_idx: int,
    max_background: int = 80,
) -> np.ndarray:
    """Runtime-safe SHAP-style feature contribution.

    This avoids loading version-fragile SHAP explainer pickle files.
    It estimates each feature contribution by replacing that feature in the
    background data with the current input value and measuring probability shift.
    """
    x = to_dense_array(x_processed, dtype=np.float32).reshape(1, -1)
    bg = sample_rows(background, max_rows=max_background)

    if bg.shape[1] != x.shape[1]:
        raise ValueError(
            f"Background feature count ({bg.shape[1]}) does not match input feature count ({x.shape[1]})."
        )

    baseline = float(np.mean(predict_fn(bg)[:, class_idx]))
    n_features = x.shape[1]
    contributions = np.zeros(n_features, dtype=float)

    for j in range(n_features):
        perturbed = bg.copy()
        perturbed[:, j] = x[0, j]
        prob_with_feature = float(np.mean(predict_fn(perturbed)[:, class_idx]))
        contributions[j] = prob_with_feature - baseline

    return contributions


def compute_lime_style_contributions(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x_processed: np.ndarray,
    background: np.ndarray,
    class_idx: int,
    n_samples: int = 250,
    seed: int = 42,
) -> np.ndarray:
    """Runtime-safe LIME-style local surrogate contribution.

    The method creates local perturbations by mixing the current input with
    background rows, fits a weighted Ridge surrogate, and reports local feature
    contributions for the selected class probability.
    """
    x = to_dense_array(x_processed, dtype=np.float32).reshape(1, -1)
    bg = sample_rows(background, max_rows=max(50, min(100, n_samples)), seed=seed)

    if bg.shape[1] != x.shape[1]:
        raise ValueError(
            f"Background feature count ({bg.shape[1]}) does not match input feature count ({x.shape[1]})."
        )

    rng = np.random.default_rng(seed)
    n_features = x.shape[1]
    base_idx = rng.integers(0, len(bg), size=n_samples)
    base_rows = bg[base_idx].copy()

    # Keep each feature from current input with p=0.5, otherwise use background value.
    masks = rng.random((n_samples, n_features)) < 0.5
    z = np.where(masks, x, base_rows).astype(np.float32)

    # Always include the exact current instance.
    z[0] = x[0]

    probs = predict_fn(z)[:, class_idx]

    scale = np.std(bg, axis=0)
    scale[scale == 0] = 1.0
    scaled_diff = (z - x) / scale
    distances = np.sqrt(np.sum(scaled_diff**2, axis=1))
    kernel_width = max(np.sqrt(n_features) * 0.75, 1.0)
    weights = np.exp(-(distances**2) / (kernel_width**2))

    surrogate = Ridge(alpha=1.0, random_state=seed)
    surrogate.fit(z, probs, sample_weight=weights)

    bg_mean = np.mean(bg, axis=0)
    contributions = surrogate.coef_ * (x[0] - bg_mean)
    return np.asarray(contributions, dtype=float)


def build_contribution_df(
    contributions: np.ndarray,
    feature_names: List[str],
    top_n: int = 15,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Contribution": contributions,
        }
    )
    df["AbsContribution"] = df["Contribution"].abs()
    df["Direction"] = np.where(
        df["Contribution"] >= 0,
        "Supports selected recruiter",
        "Reduces selected recruiter",
    )
    df = df.sort_values("AbsContribution", ascending=False).head(top_n)
    return df.sort_values("Contribution", ascending=True)


def clean_transformed_feature_name(name: str) -> str:
    """Remove transformer prefixes such as cat__ / num__ for easier matching."""
    name = str(name)
    if "__" in name:
        name = name.split("__", 1)[1]
    return name


def readable_input_label(col_name: str) -> str:
    """Make original input column names easier to read in the LIME display."""
    label = col_name.replace("_Anon", "").replace("_", " ")
    replacements = {
        "JobType": "Job Type",
        "JobLevel": "Job Level",
        "JobPriority": "Job Priority",
        "ReasonToRecruit": "Reason To Recruit",
    }
    return replacements.get(label, label)


def get_selected_category_feature_indices(
    feature_names: List[str],
    col_name: str,
    selected_value: Any,
) -> List[int]:
    """Return encoded one-hot columns that represent the selected category only.

    This prevents LIME from displaying inactive categories such as BusinessUnit 2
    when the current input is BusinessUnit 1.
    """
    selected_text = str(selected_value).strip()
    indices: List[int] = []

    for idx, feature_name in enumerate(feature_names):
        clean_name = clean_transformed_feature_name(feature_name).strip()

        # Most sklearn OneHotEncoder names look like:
        # Business_Unit_Anon_BusinessUnit 1
        expected_prefix = f"{col_name}_"
        if clean_name.startswith(expected_prefix):
            category_part = clean_name[len(expected_prefix) :].strip()
            if category_part == selected_text:
                indices.append(idx)
                continue

        # Fallback for slightly different naming formats.
        if col_name in clean_name and selected_text in clean_name:
            indices.append(idx)

    return indices


def get_numeric_feature_indices(feature_names: List[str], col_name: str) -> List[int]:
    """Return transformed feature indices for one numeric input column."""
    indices: List[int] = []
    for idx, feature_name in enumerate(feature_names):
        clean_name = clean_transformed_feature_name(feature_name).strip()
        if clean_name == col_name:
            indices.append(idx)
    return indices


def build_lime_input_only_contribution_df(
    contributions: np.ndarray,
    feature_names: List[str],
    raw_df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Build a LIME display table using only the current raw input fields.

    LIME is local, but the model uses one-hot encoded features internally.
    This function maps encoded contributions back to the selected input values
    and hides inactive dummy categories.
    """
    row = raw_df.iloc[0].to_dict()
    records: List[Dict[str, Any]] = []

    for col_name, value in row.items():
        if pd.isna(value):
            continue

        if isinstance(value, str):
            indices = get_selected_category_feature_indices(
                feature_names=feature_names,
                col_name=col_name,
                selected_value=value,
            )
        else:
            indices = get_numeric_feature_indices(
                feature_names=feature_names,
                col_name=col_name,
            )

        contribution = float(np.sum(contributions[indices])) if indices else 0.0

        records.append(
            {
                "Feature": f"{readable_input_label(col_name)} = {value}",
                "Input Field": readable_input_label(col_name),
                "Input Value": value,
                "Contribution": contribution,
                "Direction": (
                    "Supports selected recruiter"
                    if contribution >= 0
                    else "Reduces selected recruiter"
                ),
                "AbsContribution": abs(contribution),
            }
        )

    if not records:
        return build_contribution_df(contributions, feature_names, top_n=top_n)

    df = pd.DataFrame(records)
    df = df.sort_values("AbsContribution", ascending=False).head(top_n)
    return df.sort_values("Contribution", ascending=True)


def plot_contribution_chart(df: pd.DataFrame, title: str, subtitle: str) -> go.Figure:
    colors = [C_POS if v >= 0 else C_NEG for v in df["Contribution"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["Feature"],
            x=df["Contribution"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.4f}" for v in df["Contribution"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.5f}<extra></extra>",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>{subtitle}</sup>", font=dict(color=TEXT_H, size=16)),
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        margin=dict(l=10, r=80, t=70, b=30),
        height=max(430, 34 * len(df) + 140),
        font=dict(family=FONT, size=12, color=TEXT_BODY),
        xaxis=dict(
            title="Contribution to selected recruiter probability",
            zeroline=True,
            zerolinecolor=TEXT_MUTED,
            showgrid=True,
            gridcolor=BORDER,
            tickfont=dict(color=TEXT_MUTED),
        ),
        yaxis=dict(tickfont=dict(color=TEXT_BODY), showgrid=False),
        showlegend=False,
    )
    return fig


def explain_prediction(
    method: str,
    artifact: Dict[str, Any],
    raw_df: pd.DataFrame,
    class_idx: int,
    top_n: int = 15,
) -> Tuple[pd.DataFrame, go.Figure]:
    x_processed = get_processed_input(artifact, raw_df)
    feature_names = ensure_feature_names(artifact.get("feature_names"), x_processed.shape[1])
    predict_fn = get_processed_predict_fn(artifact)

    if method == "shap":
        background = artifact.get("shap_background")
        if background is None:
            raise RuntimeError("SHAP background file is missing for this model.")
        contributions = compute_shap_style_contributions(
            predict_fn=predict_fn,
            x_processed=x_processed,
            background=background,
            class_idx=class_idx,
            max_background=80,
        )
        df = build_contribution_df(contributions, feature_names, top_n=top_n)
        fig = plot_contribution_chart(
            df,
            "SHAP-style feature contribution",
            "Runtime-safe approximation using saved background data",
        )
        return df, fig

    if method == "lime":
        background = artifact.get("lime_background")
        if background is None:
            raise RuntimeError("LIME background file is missing for this model.")
        contributions = compute_lime_style_contributions(
            predict_fn=predict_fn,
            x_processed=x_processed,
            background=background,
            class_idx=class_idx,
            n_samples=250,
        )
        df = build_lime_input_only_contribution_df(
            contributions=contributions,
            feature_names=feature_names,
            raw_df=raw_df,
            top_n=top_n,
        )
        fig = plot_contribution_chart(
            df,
            "Local explanation for this prediction",
            "Only the selected input values are shown; background data is used internally",
        )
        return df, fig

    raise ValueError(f"Unknown explanation method: {method}")

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
feature_metadata, input_options, label_encoder, shared_status = load_shared_artifacts()
models, model_status = load_all_models()

model_count = len(models)
class_count = len(getattr(label_encoder, "classes_", [])) if label_encoder is not None else 0

st.markdown(
    f"""
<div class="app-header">
  <div class="app-header-inner">
    <div class="app-header-left">
      <div class="app-badge"><span class="app-badge-icon">🤖</span> AI Recruitment Recommender System</div>
      <p class="app-subtitle">Predict the best recruiter-job fit using machine learning and neural network recommendations with SHAP/LIME-style explanations.</p>
    </div>
    <div class="header-stats">
      <div class="header-chip"><div class="header-chip-label">Engine</div><div class="header-chip-value">AI Powered</div></div>
      <div class="header-chip"><div class="header-chip-label">Output</div><div class="header-chip-value">Top-3 Match</div></div>
      <div class="header-chip"><div class="header-chip-label">Models Loaded</div><div class="header-chip-value">{model_count}/7</div></div>
      <div class="header-chip"><div class="header-chip-label">Metric</div><div class="header-chip-value">Confidence Score</div></div>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# with st.expander("Model Loading Status", expanded=False):
#     for item in shared_status + model_status:
#         st.write(item)
#     for name, artifact in models.items():
#         warnings = artifact.get("warnings", [])
#         if warnings:
#             st.write(f"**{name} explanation warnings:**")
#             for warning in warnings:
#                 st.write(f"- ⚠️ {warning}")

if label_encoder is None:
    st.error("label_encoder_target.pkl could not be loaded. The app cannot map model outputs to recruiter names.")
    st.stop()

if not models:
    st.error("No models were loaded. Please check your models/ folder structure and file names.")
    st.stop()

categorical_cols = feature_metadata.get("categorical_cols", DEFAULT_CATEGORICAL_COLS)
numerical_cols = feature_metadata.get("numerical_cols", DEFAULT_NUMERICAL_COLS)

# -----------------------------------------------------------------------------
# Main layout
# -----------------------------------------------------------------------------
col_form, col_results = st.columns([1, 1.45], gap="large")

with col_form:
    with st.form("prediction_form"):
        st.markdown('<div class="sec-label">Job Details</div>', unsafe_allow_html=True)

        cat_vals: Dict[str, Any] = {}
        for i in range(0, len(categorical_cols), 2):
            cols = st.columns(2)
            for j, col_name in enumerate(categorical_cols[i : i + 2]):
                with cols[j]:
                    options = get_options_for_column(input_options, col_name)
                    label = col_name.replace("_Anon", "").replace("_", " ")
                    if options:
                        cat_vals[col_name] = st.selectbox(label, options, key=f"cat_{col_name}")
                    else:
                        cat_vals[col_name] = st.text_input(label, value="", key=f"cat_{col_name}")

        st.markdown(
            '<div class="sec-label" style="margin-top:1.25rem">Quantitative Metrics</div>',
            unsafe_allow_html=True,
        )
        
        num_vals: Dict[str, Any] = {}
        num_columns = st.columns(len(numerical_cols))
        for idx, col_name in enumerate(numerical_cols):
            with num_columns[idx]:
                cfg = get_numeric_config(input_options, col_name)
                label = col_name.replace("_", " ")

                value = st.number_input(
                    label,
                    min_value=int(cfg["min"]),
                    max_value=int(cfg["max"]),
                    value=int(cfg["default"]),
                    step=int(cfg["step"]),
                    key=f"num_{col_name}",
                    format="%d",
                )

                num_vals[col_name] = int(value)

        st.markdown(
            '<div class="sec-label" style="margin-top:1.25rem">Model Selection</div>',
            unsafe_allow_html=True,
        )

        model_choice = st.selectbox("Prediction Model", list(models.keys()))
        submitted = st.form_submit_button("Find Best Recruiters →", use_container_width=True)

if submitted:
    raw_input_df = build_raw_input_df(cat_vals, num_vals, feature_metadata)
    artifact = models[model_choice]
    try:
        probabilities = predict_proba_raw(artifact, raw_input_df)
        class_names = np.asarray(label_encoder.classes_)
        if len(probabilities) != len(class_names):
            raise ValueError(
                f"Model returned {len(probabilities)} probabilities, but label encoder has {len(class_names)} classes."
            )

        top3_idx = np.argsort(probabilities)[-3:][::-1]
        top3_probs = probabilities[top3_idx]
        top3_recruiters = label_encoder.inverse_transform(top3_idx)

        st.session_state["latest_prediction"] = {
            "model_choice": model_choice,
            "raw_input_df": raw_input_df,
            "probabilities": probabilities,
            "top3_idx": top3_idx,
            "top3_probs": top3_probs,
            "top3_recruiters": top3_recruiters,
            "selected_class_idx": int(top3_idx[0]),
            "selected_recruiter": str(top3_recruiters[0]),
        }
        # Clear previous explanations when a new prediction is made.
        st.session_state.pop("latest_shap", None)
        st.session_state.pop("latest_lime", None)
    except Exception as exc:
        st.session_state.pop("latest_prediction", None)
        st.error(f"Prediction error for {model_choice}: {exc}")

with col_results:
    prediction = st.session_state.get("latest_prediction")

    if not prediction:
        st.markdown(
            """
            <div class="empty-state">
              <div class="empty-icon">🎯</div>
              <div class="empty-text">
                Fill in the job details on the left<br>and click <strong>Find Best Recruiters</strong> to see results.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        model_choice = prediction["model_choice"]
        artifact = models[model_choice]
        probabilities = prediction["probabilities"]
        top3_recruiters = prediction["top3_recruiters"]
        top3_probs = prediction["top3_probs"]
        selected_class_idx = prediction["selected_class_idx"]
        selected_recruiter = prediction["selected_recruiter"]
        raw_input_df = prediction["raw_input_df"]

        tab_rec, tab_shap, tab_lime = st.tabs(
            ["Recommendations", "SHAP Explanation", "LIME Explanation"]
        )

        with tab_rec:
            st.markdown('<div class="sec-label">Top Recommendations</div>', unsafe_allow_html=True)

            pill_cls = ["rp-1", "rp-2", "rp-3"]
            fill_cls = ["prob-fill-1", "prob-fill-2", "prob-fill-3"]
            rank_lbl = ["#1", "#2", "#3"]

            for recruiter, prob, pc, fc, rl in zip(top3_recruiters, top3_probs, pill_cls, fill_cls, rank_lbl):
                bar_pct = float(prob) * 100
                st.markdown(
                    f"""
                    <div class="rank-card">
                      <div class="rank-pill {pc}">{rl}</div>
                      <div class="rank-info">
                        <div class="rank-name">{recruiter}</div>
                        <div class="prob-track">
                          <div class="{fc}" style="width:{bar_pct:.1f}%"></div>
                        </div>
                      </div>
                      <div class="rank-pct">{prob:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                '<div class="sec-label" style="margin-top:1.5rem">Recommendation Confidence Score — All Recruiters</div>',
                unsafe_allow_html=True,
            )

            all_recruiters = np.asarray(label_encoder.classes_)
            sort_idx = np.argsort(probabilities)[::-1]
            sorted_names = all_recruiters[sort_idx]
            sorted_probs = probabilities[sort_idx]

            bar_colors = []
            for name in sorted_names:
                if name == top3_recruiters[0]:
                    bar_colors.append(C_RANK1)
                elif len(top3_recruiters) > 1 and name == top3_recruiters[1]:
                    bar_colors.append(C_RANK2)
                elif len(top3_recruiters) > 2 and name == top3_recruiters[2]:
                    bar_colors.append(C_RANK3)
                else:
                    bar_colors.append(C_REST)

            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    y=sorted_names[::-1],
                    x=sorted_probs[::-1],
                    orientation="h",
                    marker=dict(color=bar_colors[::-1], line=dict(width=0)),
                    text=[f"{p:.1%}" for p in sorted_probs[::-1]],
                    textposition="outside",
                    textfont=dict(color=TEXT_MUTED, size=12, family=FONT),
                    hovertemplate="<b>%{y}</b><br>Match score: %{x:.2%}<extra></extra>",
                    cliponaxis=False,
                )
            )
            fig.update_layout(
                paper_bgcolor=BG_CARD,
                plot_bgcolor=BG_CARD,
                margin=dict(l=10, r=70, t=12, b=10),
                height=max(420, 28 * len(sorted_names)),
                font=dict(family=FONT, size=13, color=TEXT_BODY),
                xaxis=dict(
                    showgrid=True,
                    gridcolor=BORDER,
                    gridwidth=1,
                    zeroline=False,
                    tickformat=".0%",
                    tickfont=dict(color=TEXT_MUTED, size=12, family=FONT),
                    showline=False,
                    range=[0, min(1.0, max(sorted_probs) * 1.4)],
                ),
                yaxis=dict(
                    tickfont=dict(color=TEXT_BODY, size=12, family=FONT),
                    showgrid=False,
                    showline=False,
                    ticklabelposition="outside",
                ),
                showlegend=False,
                bargap=0.35,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with tab_shap:
            st.markdown('<div class="sec-label">Why this recruiter? — SHAP-style Explanation</div>', unsafe_allow_html=True)
            st.caption(
                f"Selected prediction: **{selected_recruiter}** using **{model_choice}**. "
            )
            if st.button("Generate SHAP Explanation", key="btn_generate_shap"):
                with st.spinner("Generating SHAP-style explanation…"):
                    try:
                        shap_df, shap_fig = explain_prediction(
                            method="shap",
                            artifact=artifact,
                            raw_df=raw_input_df,
                            class_idx=selected_class_idx,
                            top_n=15,
                        )
                        st.session_state["latest_shap"] = (shap_df, shap_fig)
                    except Exception as exc:
                        st.warning(f"SHAP explanation could not be generated: {exc}")

            if "latest_shap" in st.session_state:
                shap_df, shap_fig = st.session_state["latest_shap"]
                st.plotly_chart(shap_fig, use_container_width=True, config={"displayModeBar": False})
                display_df = shap_df.drop(columns=["AbsContribution"], errors="ignore").sort_values(
                    "Contribution", ascending=False
                )
                st.dataframe(display_df, use_container_width=True, hide_index=True)

        with tab_lime:
            st.markdown('<div class="sec-label">Local Case Explanation — LIME-style</div>', unsafe_allow_html=True)
            st.caption(
                f"Selected prediction: **{selected_recruiter}** using **{model_choice}**. "
                "This LIME-style explanation shows only the current input values that support or reduce the selected recommendation."
            )
            if st.button("Generate LIME Explanation", key="btn_generate_lime"):
                with st.spinner("Generating LIME-style explanation…"):
                    try:
                        lime_df, lime_fig = explain_prediction(
                            method="lime",
                            artifact=artifact,
                            raw_df=raw_input_df,
                            class_idx=selected_class_idx,
                            top_n=15,
                        )
                        st.session_state["latest_lime"] = (lime_df, lime_fig)
                    except Exception as exc:
                        st.warning(f"LIME explanation could not be generated: {exc}")

            if "latest_lime" in st.session_state:
                lime_df, lime_fig = st.session_state["latest_lime"]
                st.plotly_chart(lime_fig, use_container_width=True, config={"displayModeBar": False})
                display_df = lime_df.drop(columns=["AbsContribution"], errors="ignore").sort_values(
                    "Contribution", ascending=False
                )
                st.dataframe(display_df, use_container_width=True, hide_index=True)
