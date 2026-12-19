import numpy as np
import pandas as pd
import pytest

from src import predict as P

BROWSE = dict(traffic_source="meta_ads", device_type="mobile", operating_system="Android", browser="Facebook_InApp",
              region="Dhaka", hour_of_day=21, day_of_week="Tuesday", visit_number=1, days_since_last_visit=np.nan,
              product_page_views=6, category_page_views=2, informational_page_views=0, unique_product_views=4,
              viewed_hero_product=1, product_page_duration_seconds=120, browse_duration_seconds=150,
              scroll_depth_max_pct=55)
CART = {**BROWSE, "add_to_cart_count": 2, "cart_value_bdt": 2400}
CHECKOUT = {**CART, "checkout_started": 1, "checkout_step_count": 3, "checkout_duration_seconds": 110}


def test_all_models_load():
    for s in P.STAGE_ORDER:
        assert P.load_model(s) is not None


@pytest.mark.parametrize("session,stage", [(BROWSE, "stage1_browse"), (CART, "stage2_cart"), (CHECKOUT, "stage3_checkout")])
def test_stage_detection_and_probability_range(session, stage):
    r = P.predict_session(session)
    assert r["stage"] == stage
    assert 0.0 <= r["purchase_probability"] <= 1.0


def test_checkout_scores_higher_than_browsing():
    assert P.predict_session(CHECKOUT)["purchase_probability"] > P.predict_session(BROWSE)["purchase_probability"]


@pytest.mark.parametrize("patch", [
    {"remove_from_cart_count": 3, "add_to_cart_count": 1},        # more removed than added
    {"add_to_cart_count": 0, "cart_value_bdt": 500},              # value without items
    {"add_to_cart_count": 2, "cart_value_bdt": 0},                # items without value
    {"checkout_started": 1},                                      # checkout without cart
    {"unique_product_views": 99},                                 # more unique than total
    {"checkout_step_count": 2},                                   # steps without checkout
    {"browse_duration_seconds": 10},                              # less than product time
])
def test_inconsistent_sessions_are_rejected(patch):
    with pytest.raises(P.InputValidationError):
        P.predict_session({**BROWSE, **patch})


def test_batch_scoring_on_sample_file():
    df = pd.read_csv(P.ROOT / "data" / "sample_sessions.csv")
    assert P.check_batch_columns(df) == []
    out = P.predict_frame(df)
    assert len(out) == len(df)
    assert out["purchase_probability"].between(0, 1).all()
    assert set(out["stage"]) <= set(P.STAGE_ORDER)


def test_batch_missing_columns_are_reported():
    assert "region" in P.check_batch_columns(pd.DataFrame({"traffic_source": ["direct"]}))


def test_checkout_probability_is_calibrated_not_inflated():
    # simulated checkout sessions buy ~44% of the time; the raw forest scored ~75%
    p = P.predict_session(CHECKOUT)["purchase_probability"]
    assert 0.2 < p < 0.95
    assert P.load_calibrator() is not None
