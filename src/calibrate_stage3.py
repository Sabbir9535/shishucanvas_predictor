"""Fit a small probability calibrator for the checkout-stage Random Forest.

The Random Forest was trained with class weights, which pushes its raw probabilities far above the real
purchase rate (e.g. ~75% average on checkout sessions where about 44% actually buy). This script learns a
one-feature logistic (Platt) mapping from the forest's out-of-fold scores to observed outcomes, using the
TRAINING split only (same split as the Colab notebook: test_size=0.2, stratified, random_state=42).

Run once after (re)training:   python -m src.calibrate_stage3
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src import predict as P

STAGE = "stage3_checkout"


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def main() -> None:
    df = pd.read_csv(P.ROOT / "data" / "shishucanvas-dataset.csv")
    y = df["purchase"]
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, stratify=y, random_state=42)

    feats = P.add_derived(df.drop(columns=["purchase"]))
    cfg = P.load_info()["stages"][STAGE]
    cols = cfg["numeric_features"] + cfg["categorical_features"]
    X = feats[cols]

    pipe = P.load_model(STAGE)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(clone(pipe), X.loc[train_idx], y.loc[train_idx], cv=cv, method="predict_proba")[:, 1]
    oof = pd.Series(oof, index=train_idx)

    chk_train = feats.loc[train_idx, "checkout_started"] == 1
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit(oof[chk_train]), y.loc[train_idx][chk_train])

    chk_test = feats.loc[test_idx, "checkout_started"] == 1
    raw = pipe.predict_proba(X.loc[test_idx][chk_test])[:, 1]
    cal_p = cal.predict_proba(logit(raw))[:, 1]
    yt = y.loc[test_idx][chk_test]
    out = {
        "stage": STAGE,
        "fitted_on": "out-of-fold scores of training-split checkout sessions",
        "n_fit": int(chk_train.sum()), "n_test_checkout_sessions": int(chk_test.sum()),
        "test_actual_purchase_rate": float(yt.mean()),
        "test_mean_raw": float(raw.mean()), "test_mean_calibrated": float(cal_p.mean()),
        "test_brier_raw": float(brier_score_loss(yt, raw)), "test_brier_calibrated": float(brier_score_loss(yt, cal_p)),
        "test_roc_auc_within_checkout": float(roc_auc_score(yt, raw)),
    }
    joblib.dump(cal, P.MODELS_DIR / "stage3_calibrator.joblib")
    (P.MODELS_DIR / "calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
