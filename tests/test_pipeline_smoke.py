"""Smoke tests on a small SYNTHETIC dataset (the real Online Retail II file is not needed).

Run:  python -m pytest tests -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import pipeline  # noqa: E402
import segment_rules  # noqa: E402

ALLOWED_SEGMENTS = {"Champions", "Potential Loyalists", "New / Promising", "At Risk", "Lost / Hibernating"}


def make_raw(n_customers=300, days=730, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2010-01-01")
    rows, inv = [], 10000
    for cid in range(12000, 12000 + n_customers):
        active_until = rng.integers(60, days)                    # some customers stop buying early
        rate = rng.choice([0.01, 0.03, 0.08])
        for d in range(0, active_until):
            if rng.random() < rate:
                inv += 1
                for _ in range(rng.integers(1, 5)):
                    rows.append((str(inv), f"P{rng.integers(1, 60)}", "ITEM", int(rng.integers(1, 12)),
                                 start + pd.Timedelta(days=d, hours=int(rng.integers(8, 18))),
                                 float(rng.uniform(1, 20)), float(cid), "United Kingdom"))
    raw = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
                                      "Price", "Customer ID", "Country"])
    dirty = raw.sample(40, random_state=1).copy()                # rows the cleaning step must remove
    dirty["Invoice"] = "C" + dirty["Invoice"]
    dirty["Quantity"] = -dirty["Quantity"]
    no_cust = raw.sample(40, random_state=2).copy()
    no_cust["Customer ID"] = np.nan
    postage = raw.sample(20, random_state=3).copy()
    postage["StockCode"] = "POST"
    return pd.concat([raw, dirty, no_cust, postage, raw.head(25)], ignore_index=True)   # last part = duplicates


@pytest.fixture(scope="module")
def raw():
    return make_raw()


def test_cleaning_removes_bad_rows(raw):
    df = pipeline.clean_transactions(raw)
    assert not df["Invoice"].astype(str).str.startswith("C").any()
    assert df["Customer ID"].notna().all()
    assert (df["Quantity"] > 0).all() and (df["Price"] > 0).all()
    assert not (df["StockCode"] == "POST").any()
    assert not df.duplicated().any()


def test_features_use_only_data_before_cutoff(raw):
    df = pipeline.clean_transactions(raw)
    cutoff = df["InvoiceDate"].min() + pd.Timedelta(days=400)
    full = pipeline.build_features(df, cutoff)
    truncated = pipeline.build_features(df[df["InvoiceDate"] < cutoff], cutoff)   # future rows removed
    pd.testing.assert_frame_equal(full.sort_index(), truncated.sort_index())


def test_segment_rule_names():
    z = pd.DataFrame({"Recency": [-1, -1, -1, 1, 1], "Frequency": [1, 1, -1, 1, -1],
                      "Monetary": [1, -1, -1, -1, -1]})
    assert [segment_rule for segment_rule in z.apply(segment_rules.name_one, axis=1)] == [
        "Champions", "Potential Loyalists", "New / Promising", "At Risk", "Lost / Hibernating"]


def test_full_pipeline_writes_artifacts(raw, tmp_path):
    summary = pipeline.run_pipeline(raw, tmp_path, fast=True, use_xgb=False)
    for key in ("rfm", "churn_model", "churn_meta", "churn_scores", "kmeans_model", "segment_names"):
        assert (tmp_path / config.ARTIFACTS[key][0]).exists(), key
    meta = json.loads((tmp_path / config.ARTIFACTS["churn_meta"][0]).read_text())
    assert meta["best_model"] in meta["cv_f1"]                       # winner chosen by cross-validation
    assert meta["cv_roc_auc"].keys() == meta["cv_f1"].keys()
    assert meta["target"].endswith("90 days)")
    rfm = pd.read_csv(tmp_path / config.ARTIFACTS["rfm"][0])
    assert {n.split(" (Cluster")[0] for n in rfm["Segment"].unique()} <= ALLOWED_SEGMENTS
    assert 0 <= summary["test_metrics"]["ROC-AUC"] <= 1


# ---------------------------------------------------------------- retention add-ons
import retention_extras  # noqa: E402


def test_cohort_table_shape_and_first_month(raw):
    df = pipeline.clean_transactions(raw)
    c = retention_extras.cohort_retention(df)
    assert (c["M0"] == 1.0).all()
    assert c["Customers"].sum() == df["Customer ID"].nunique()
    last_month = str(df["InvoiceDate"].max().to_period("M"))
    row = c[c["Cohort"] == last_month]
    if len(row):                                                       # a cohort starting in the last month has no future yet
        assert row.drop(columns=["Cohort", "Customers", "M0"]).isna().all(axis=None)
    first = c.iloc[0]
    assert first["M1"] == first["M1"]                                  # oldest cohort has a real M1 value (not NaN)


def test_affinity_and_first_order_outputs(raw):
    df = pipeline.clean_transactions(raw)
    a = retention_extras.product_affinity(df, top_n=60, min_invoices=2)
    assert {"Product A", "Product B", "Lift"} <= set(a.columns)
    assert (a["Lift"] > 0).all()
    f = retention_extras.first_order_products(df, min_customers=2)
    assert f["RepeatRate"].between(0, 1).all()


def test_campaign_roi_logic():
    scores = pd.DataFrame({"ChurnProbability": [0.9, 0.8, 0.1, 0.05], "Monetary": [900, 500, 800, 100],
                           "TenureDays": [180, 180, 180, 180]})
    r = retention_extras.campaign_roi(scores, n_target=2, contact_cost=1, discount=0, save_rate=0.5, margin=0.3)
    assert r["customers"] == 2
    expected_revenue = 0.5 * (0.9 * 450 + 0.8 * 250)
    assert r["saved_revenue"] == pytest.approx(expected_revenue)
    assert r["net"] == pytest.approx(expected_revenue * 0.3 - 2)
    with_discount = retention_extras.campaign_roi(scores, 2, 1, 0.2, 0.5, 0.3)
    assert with_discount["net"] < r["net"]                            # a discount always costs something
    assert retention_extras.campaign_roi(scores, 4, 1, 0, 0.5, 0.3)["customers"] == 4


def test_shared_campaign_roster_and_small_contact_limit():
    scores = pd.DataFrame({"Customer ID": [101, 102, 103], "ChurnProbability": [0.9, 0.4, 0.5],
                           "Monetary": [100, 700, 200], "TenureDays": [90, 90, 90]})
    selected = retention_extras.select_campaign_customers(scores, 2)
    assert selected["Customer ID"].tolist() == [102, 103]
    for discount in (0, 0.1):
        from_scores = retention_extras.campaign_roi(scores, 2, 1, discount, 0.15, 0.3)
        from_selection = retention_extras.estimate_campaign_roi(selected, 1, discount, 0.15, 0.3)
        pd.testing.assert_frame_equal(selected, from_scores["targets"])
        assert from_scores["net"] == from_selection["net"]
    assert len(retention_extras.select_campaign_customers(scores, 1000)) == 3


def test_precision_at_k_preserves_row_order_at_score_ties():
    predictions = pd.DataFrame({"Churn_True": [1, 0, 1, 0],
                                "xgb": [0.9, 0.8, 0.8, 0.1],
                                "baseline": [0.4, 0.1, 0.9, 0.2]})
    result = retention_extras.precision_at_k(predictions, {"XGBoost": "xgb", "Recency": "baseline"}, (2, 3, 5))
    assert result["Contact limit"].tolist() == [2, 3]
    assert result["XGBoost"].tolist() == [0.5, 2 / 3]
    assert result["Recency"].tolist() == [1, 2 / 3]


def test_lift_table_top_decile_is_riskiest():
    rng = np.random.default_rng(1)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    lt = retention_extras.lift_table(pd.DataFrame({"Churn_True": y, "p": p}), "p")
    assert lt["ChurnRate"].iloc[0] > lt["ChurnRate"].iloc[-1]
