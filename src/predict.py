"""Loading the trained models and turning visitor-session features into purchase probabilities.

Three stage models were trained in Google Colab (see notebooks/shishucanvas_colab_train.ipynb):

* stage1_browse    - visitor is only browsing (no cart items)
* stage2_cart      - visitor has items in the cart
* stage3_checkout  - visitor has started checkout

The stage is chosen automatically from the session itself, so a session that has reached checkout
is always scored by the checkout model.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "reports" / "model_results"

STAGE_ORDER = ["stage1_browse", "stage2_cart", "stage3_checkout"]
STAGE_LABELS = {
    "stage1_browse": "Stage 1 - Browsing",
    "stage2_cart": "Stage 2 - Cart",
    "stage3_checkout": "Stage 3 - Checkout",
}
WEEKEND_DAYS = ["Friday", "Saturday"]  # Bangladesh weekend, same rule used when the dataset was generated

# Columns every session needs before derived features are added (used for batch CSV validation).
RAW_REQUIRED = [
    "traffic_source", "device_type", "operating_system", "browser", "region", "hour_of_day", "day_of_week",
    "visit_number", "product_page_views", "category_page_views", "informational_page_views",
    "unique_product_views", "viewed_hero_product", "product_page_duration_seconds", "scroll_depth_max_pct",
]
CART_COLUMNS = ["add_to_cart_count", "remove_from_cart_count", "cart_item_count", "cart_value_bdt"]
CHECKOUT_COLUMNS = ["checkout_started", "checkout_step_count", "checkout_duration_seconds"]


class InputValidationError(ValueError):
    """Raised when a session has impossible or inconsistent values."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


# ---------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def load_info() -> dict:
    return json.loads((MODELS_DIR / "model_info.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    return json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))


def load_comparison() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "model_comparison.csv")


@lru_cache(maxsize=3)
def load_model(stage: str):
    path = MODELS_DIR / load_info()["stages"][stage]["model_file"]
    try:
        return joblib.load(path)
    except AttributeError as exc:  # typical when scikit-learn differs from the training version
        raise RuntimeError(
            "The saved model could not be loaded. It was trained with scikit-learn 1.6.1. "
            "Run: pip install scikit-learn==1.6.1 joblib==1.6.0"
        ) from exc


@lru_cache(maxsize=1)
def load_calibrator():
    """Optional Platt calibrator for the checkout-stage forest (see src/calibrate_stage3.py)."""
    path = MODELS_DIR / "stage3_calibrator.joblib"
    return joblib.load(path) if path.exists() else None


def load_calibration_report() -> dict | None:
    path = MODELS_DIR / "calibration.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def baseline_rate() -> float:
    return float(load_info()["positive_rate"])


# ---------------------------------------------------------------- feature preparation
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add every feature the models need but a user/CSV may not provide directly."""
    d = df.copy()
    for c in CART_COLUMNS + CHECKOUT_COLUMNS:
        if c not in d.columns:
            d[c] = np.nan
    d["add_to_cart_count"] = d["add_to_cart_count"].fillna(0)
    d["remove_from_cart_count"] = d["remove_from_cart_count"].fillna(0)
    d["cart_item_count"] = d["cart_item_count"].fillna(d["add_to_cart_count"] - d["remove_from_cart_count"])
    d["cart_value_bdt"] = d["cart_value_bdt"].fillna(0)
    d["checkout_started"] = d["checkout_started"].fillna(0)
    d["checkout_step_count"] = d["checkout_step_count"].fillna(0)
    d["checkout_duration_seconds"] = d["checkout_duration_seconds"].fillna(0)

    if "is_weekend" not in d.columns:
        d["is_weekend"] = d["day_of_week"].isin(WEEKEND_DAYS).astype(int)
    if "is_returning_visitor" not in d.columns:
        d["is_returning_visitor"] = (d["visit_number"] > 1).astype(int)
    if "days_since_last_visit" not in d.columns:
        d["days_since_last_visit"] = np.nan
    if "total_page_views" not in d.columns:
        d["total_page_views"] = d["product_page_views"] + d["category_page_views"] + d["informational_page_views"]
    if "avg_seconds_per_page" not in d.columns:
        d["avg_seconds_per_page"] = (d["product_page_duration_seconds"] / d["total_page_views"].clip(lower=1)).round(1)
    if "browse_duration_seconds" not in d.columns and "session_duration_seconds" in d.columns:
        d["browse_duration_seconds"] = (d["session_duration_seconds"] - d["checkout_duration_seconds"]).clip(lower=0)
    if "shipping_area" not in d.columns:
        d["shipping_area"] = np.where(d["checkout_started"] == 1,
                                      np.where(d["region"] == "Dhaka", "dhaka", "outside_dhaka"), "none")
    # first visit has no previous visit
    d.loc[d["visit_number"] <= 1, "days_since_last_visit"] = np.nan
    return d


def detect_stage(d: pd.DataFrame) -> pd.Series:
    stage = np.where(d["checkout_started"] == 1, "stage3_checkout",
                     np.where(d["cart_item_count"] > 0, "stage2_cart", "stage1_browse"))
    return pd.Series(stage, index=d.index, name="stage")


def validate_session(d: pd.DataFrame) -> list[str]:
    """Logical consistency checks for ONE session (one-row frame). Returns a list of problems."""
    r = d.iloc[0]
    p: list[str] = []
    if r["unique_product_views"] > r["product_page_views"]:
        p.append("Unique products viewed cannot be more than product page views.")
    if r["product_page_views"] == 0 and r["unique_product_views"] > 0:
        p.append("Unique products viewed must be 0 when there are no product page views.")
    if r["remove_from_cart_count"] > r["add_to_cart_count"]:
        p.append("Removed items cannot be more than added items.")
    if r["cart_item_count"] > 0 and r["cart_value_bdt"] <= 0:
        p.append("Cart value must be greater than 0 when the cart has items.")
    if r["cart_item_count"] == 0 and r["cart_value_bdt"] > 0:
        p.append("Cart value must be 0 when the cart is empty.")
    if r["checkout_started"] == 1 and r["cart_item_count"] <= 0:
        p.append("Checkout cannot start with an empty cart.")
    if r["checkout_started"] == 1 and r["checkout_step_count"] < 1:
        p.append("A started checkout must have at least 1 checkout step.")
    if r["checkout_started"] == 0 and (r["checkout_step_count"] > 0 or r["checkout_duration_seconds"] > 0):
        p.append("Checkout steps and duration must be 0 when checkout has not started.")
    if r["product_page_duration_seconds"] > r.get("browse_duration_seconds", np.inf):
        p.append("Browsing time must be at least the time spent on product pages.")
    if r["visit_number"] < 1:
        p.append("Visit number must be 1 or more.")
    return p


# ---------------------------------------------------------------- prediction
def risk_band(lift: float) -> str:
    if lift < 1:
        return "Below average"
    if lift < 3:
        return "Above average"
    if lift < 10:
        return "High"
    return "Very high"


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Score many sessions. Each row is scored by the model of the stage it has reached."""
    d = add_derived(df)
    info = load_info()
    d["stage"] = detect_stage(d)
    d["purchase_probability"] = np.nan
    for stage, sub in d.groupby("stage"):
        cfg = info["stages"][stage]
        cols = cfg["numeric_features"] + cfg["categorical_features"]
        missing = [c for c in cols if c not in sub.columns]
        if missing:
            raise InputValidationError([f"Missing columns: {', '.join(missing)}"])
        X = sub[cols].copy()
        for c in cfg["numeric_features"]:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        proba = load_model(stage).predict_proba(X)[:, 1]
        if stage == "stage3_checkout" and load_calibrator() is not None:
            proba = load_calibrator().predict_proba(_logit(proba))[:, 1]
        d.loc[sub.index, "purchase_probability"] = proba
    base = baseline_rate()
    d["lift_vs_average"] = d["purchase_probability"] / base
    d["risk_band"] = d["lift_vs_average"].apply(risk_band)
    return d


def predict_session(session: dict) -> dict:
    """Score one session given as a dict of raw inputs. Raises InputValidationError on bad input."""
    frame = pd.DataFrame([session])
    frame = add_derived(frame)
    problems = validate_session(frame)
    if problems:
        raise InputValidationError(problems)
    out = predict_frame(frame).iloc[0]
    stage = out["stage"]
    return {
        "stage": stage,
        "stage_label": STAGE_LABELS[stage],
        "model": load_info()["stages"][stage]["model"],
        "purchase_probability": float(out["purchase_probability"]),
        "lift_vs_average": float(out["lift_vs_average"]),
        "risk_band": out["risk_band"],
        "baseline_rate": baseline_rate(),
        "features_used": {c: out[c] for c in load_info()["stages"][stage]["numeric_features"]
                          + load_info()["stages"][stage]["categorical_features"]},
    }


def check_batch_columns(df: pd.DataFrame) -> list[str]:
    """Return the required columns that a batch CSV is missing."""
    missing = [c for c in RAW_REQUIRED if c not in df.columns]
    if "browse_duration_seconds" not in df.columns and "session_duration_seconds" not in df.columns:
        missing.append("browse_duration_seconds (or session_duration_seconds)")
    return missing
