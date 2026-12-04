"""Retention add-ons: cohort table, products bought together, first-order products, campaign ROI.

Everything here is plain pandas/numpy (no Streamlit), so it can be tested without real data.
`save_all(df, out_dir)` is called by pipeline.run_pipeline and writes three small CSV files.
"""
from itertools import combinations
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

COHORT_FILE = "cohort_retention.csv"
AFFINITY_FILE = "product_affinity.csv"
FIRST_ORDER_FILE = "first_order_products.csv"


# ------------------------------------------------------------------ cohorts
def cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Rows = month of a customer's first purchase. Columns M0, M1, ... = share of that cohort that bought
    again in the n-th calendar month after the first purchase (M0 is always 100%)."""
    d = df[["Customer ID", "InvoiceDate"]].copy()
    d["Month"] = d["InvoiceDate"].dt.to_period("M")
    first = d.groupby("Customer ID")["Month"].min().rename("Cohort")
    d = d.drop_duplicates(["Customer ID", "Month"]).join(first, on="Customer ID")
    d["Age"] = (d["Month"] - d["Cohort"]).apply(lambda x: x.n)
    counts = d.groupby(["Cohort", "Age"])["Customer ID"].nunique().unstack(fill_value=0)
    size = counts[0]
    pct = counts.div(size, axis=0)
    last = d["Month"].max()
    for cohort in pct.index:                       # months that have not happened yet are empty, not 0%
        max_age = (last - cohort).n
        pct.loc[cohort, pct.columns > max_age] = np.nan
    pct.columns = [f"M{c}" for c in pct.columns]
    out = pct.reset_index()
    out.insert(1, "Customers", size.values)
    out["Cohort"] = out["Cohort"].astype(str)
    return out


# ------------------------------------------------------------------ products bought together
def product_affinity(df: pd.DataFrame, top_n: int = 300, min_invoices: int = 50, top_pairs: int = 200) -> pd.DataFrame:
    """Pairs of products that appear on the same invoice. Lift > 1 means they are bought together more often
    than chance. Only the `top_n` most frequent products are used, to keep it fast."""
    inv = df[["Invoice", "StockCode", "Description"]].drop_duplicates(["Invoice", "StockCode"])
    n_inv = inv["Invoice"].nunique()
    freq = inv["StockCode"].value_counts()
    keep = set(freq.index[:top_n])
    names = (df.groupby("StockCode")["Description"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")
             .to_dict())
    pair_counts = Counter()
    for items in inv[inv["StockCode"].isin(keep)].groupby("Invoice")["StockCode"].apply(lambda s: sorted(set(s))):
        if 2 <= len(items) <= 40:                  # skip huge wholesale baskets, they pair everything
            pair_counts.update(combinations(items, 2))
    rows = []
    for (a, b), c in pair_counts.items():
        if c < min_invoices:
            continue
        sup = c / n_inv
        lift = sup / ((freq[a] / n_inv) * (freq[b] / n_inv))
        rows.append((names.get(a, a), names.get(b, b), a, b, c, sup, c / freq[a], lift))
    out = pd.DataFrame(rows, columns=["Product A", "Product B", "CodeA", "CodeB", "Invoices", "Support",
                                      "Confidence A->B", "Lift"])
    return out.sort_values("Lift", ascending=False).head(top_pairs).reset_index(drop=True)


# ------------------------------------------------------------------ first order -> repeat
def first_order_products(df: pd.DataFrame, min_customers: int = 40) -> pd.DataFrame:
    """For each product in a customer's FIRST order: how many customers started with it and what share
    placed at least one more order. Shows which products start loyal relationships."""
    orders = df.groupby("Customer ID")["Invoice"].nunique()
    first_inv = df.sort_values("InvoiceDate").groupby("Customer ID")["Invoice"].first()
    first_lines = df.merge(first_inv.rename("FirstInvoice"), left_on="Customer ID", right_index=True)
    first_lines = first_lines[first_lines["Invoice"] == first_lines["FirstInvoice"]]
    first_lines = first_lines.drop_duplicates(["Customer ID", "StockCode"])
    first_lines["Repeat"] = (first_lines["Customer ID"].map(orders) >= 2).astype(int)
    g = first_lines.groupby("StockCode").agg(Description=("Description", lambda s: s.mode().iat[0]),
                                             Customers=("Customer ID", "nunique"), RepeatRate=("Repeat", "mean"))
    overall = float((orders >= 2).mean())
    g = g[g["Customers"] >= min_customers].copy()
    g["OverallRepeatRate"] = overall
    return g.sort_values("RepeatRate", ascending=False).reset_index()


def save_all(df: pd.DataFrame, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cohort_retention(df).round(4).to_csv(out / COHORT_FILE, index=False)
    product_affinity(df).round(5).to_csv(out / AFFINITY_FILE, index=False)
    first_order_products(df).round(4).to_csv(out / FIRST_ORDER_FILE, index=False)
    return {"cohort": COHORT_FILE, "affinity": AFFINITY_FILE, "first_order": FIRST_ORDER_FILE}


# ------------------------------------------------------------------ campaign ROI
def expected_value_90d(scores: pd.DataFrame) -> pd.Series:
    """Rough 90-day revenue a customer brings if they stay: lifetime spend / lifetime days * 90.
    Needs the Monetary and TenureDays columns of churn_scores_current_customers.csv."""
    span = scores["TenureDays"].clip(lower=90)
    return scores["Monetary"] / span * 90


def select_campaign_customers(scores: pd.DataFrame, contact_limit: int) -> pd.DataFrame:
    """Return up to contact_limit customers ordered by churn score times estimated 90-day value."""
    ranked = scores.assign(Value90=expected_value_90d(scores))
    ranked["Priority"] = ranked["ChurnProbability"].clip(0, 1) * ranked["Value90"]
    return ranked.sort_values("Priority", ascending=False, kind="stable").head(max(0, contact_limit))


def campaign_roi(scores: pd.DataFrame, n_target: int, contact_cost: float, discount: float,
                 save_rate: float, margin: float) -> dict:
    """Estimate campaign returns for the highest-priority customers."""
    targets = select_campaign_customers(scores, n_target)
    return estimate_campaign_roi(targets, contact_cost, discount, save_rate, margin)


def estimate_campaign_roi(t: pd.DataFrame, contact_cost: float, discount: float,
                          save_rate: float, margin: float) -> dict:
    """Estimate returns for an already selected roster.

    Assumptions (all inputs, none measured from the data):
      save_rate: share of would-be churners the offer wins back
      discount:  offer size as a share of revenue; everyone targeted who buys gets it
      margin:    gross margin before the discount
    """
    p = t["ChurnProbability"].clip(0, 1)
    saved_revenue = float((p * save_rate * t["Value90"]).sum())
    saved_profit = saved_revenue * (margin - discount)
    discount_leak = float(((1 - p) * t["Value90"] * discount).sum())      # stayers who also use the offer
    cost = contact_cost * len(t) + discount_leak
    net = saved_profit - cost
    return {"customers": int(len(t)), "expected_saved_customers": float((p * save_rate).sum()),
            "saved_revenue": saved_revenue, "saved_profit": saved_profit, "cost": cost, "net": net,
            "roi": (net / cost) if cost > 0 else float("nan"), "targets": t}


def precision_at_k(test_pred: pd.DataFrame, score_columns: dict[str, str],
                   sizes: tuple[int, ...] = (200, 500, 1000)) -> pd.DataFrame:
    """Compare risk-only rankings on one holdout, with file order breaking score ties."""
    rows = {"Contact limit": [k for k in sizes if 0 < k <= len(test_pred)]}
    for label, column in score_columns.items():
        ordered = test_pred.sort_values(column, ascending=False, kind="stable")["Churn_True"]
        rows[label] = [ordered.head(k).mean() for k in rows["Contact limit"]]
    return pd.DataFrame(rows)


def lift_table(test_pred: pd.DataFrame, model_col: str, deciles: int = 10) -> pd.DataFrame:
    """Back-test on the held-out period: churn rate inside each risk decile versus the overall rate."""
    d = test_pred[["Churn_True", model_col]].copy()
    d["Decile"] = pd.qcut(d[model_col].rank(method="first", ascending=False), deciles, labels=range(1, deciles + 1))
    g = d.groupby("Decile", observed=True).agg(Customers=("Churn_True", "size"), ChurnRate=("Churn_True", "mean"))
    g["Lift"] = g["ChurnRate"] / d["Churn_True"].mean()
    return g.reset_index()
