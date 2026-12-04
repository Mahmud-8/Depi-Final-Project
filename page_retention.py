"""Page 6 - Retention Playbook: campaign ROI calculator, cohort table, products bought together."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import charts, config, data_loader, retention_extras
from utils import fmt_int, fmt_money, page_header, show_chart


def _roi_section():
    st.subheader("1. Campaign ROI calculator")
    scores = data_loader.load_scores()
    needed = ["Monetary", "TenureDays"]
    if any(c not in scores.columns for c in needed):
        st.warning("The scores file has no Monetary / TenureDays columns. Re-run build_results.py.")
        return
    st.caption("Picks the customers with the highest (churn probability x expected 90-day revenue) and estimates "
               "what a win-back campaign earns. The four inputs below are YOUR assumptions, not measured values.")
    c1, c2, c3, c4, c5 = st.columns(5)
    n = c1.number_input("Customers to contact", 50, int(len(scores)), 1000, step=50)
    cost = c2.number_input("Cost per contact (£)", 0.0, 50.0, 1.0, step=0.5)
    disc = c3.slider("Discount in the offer", 0, 30, 0, step=5, format="%d%%") / 100
    save = c4.slider("Win-back rate", 1, 50, 15, format="%d%%",
                     help="Share of would-be churners the campaign brings back.") / 100
    margin = c5.slider("Gross margin", 10, 60, 30, format="%d%%") / 100
    r = retention_extras.campaign_roi(scores, n, cost, disc, save, margin)
    m = st.columns(4)
    m[0].metric("Expected customers won back", f"{r['expected_saved_customers']:.0f}")
    m[1].metric("Revenue kept", fmt_money(r["saved_revenue"]))
    m[2].metric("Campaign cost", fmt_money(r["cost"]))
    m[3].metric("Net profit", fmt_money(r["net"]))
    if disc > 0 and r["net"] < 0:
        st.warning("With a discount the campaign loses money here: customers who would have stayed also use the "
                   "offer. Try a reminder without a discount, or contact fewer customers.")

    st.markdown("**How the result changes with the discount** (same other inputs)")
    rows = []
    for dd in (0, 0.05, 0.10, 0.15, 0.20):
        x = retention_extras.campaign_roi(scores, n, cost, dd, save, margin)
        rows.append({"Discount": f"{dd:.0%}", "Net profit (£)": round(x["net"]), "ROI": round(x["roi"], 2)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("90-day value = lifetime spend / lifetime days x 90 (a rough estimate that ignores seasonality). "
               "Churn probabilities come from the model; they are not guarantees.")
    with st.expander("Show the customers to contact"):
        t = r["targets"][["Customer ID", "Segment", "ChurnProbability", "Value90"]].round(2)
        st.dataframe(t, hide_index=True)

    tp = data_loader.load_optional_csv("churn_test_pred")
    meta = data_loader.load_meta()
    col = f"proba__{meta['best_model']}"
    if tp is not None and col in tp.columns:
        st.markdown("**Back-test: does the risk ranking work on the held-out period?**")
        lt = retention_extras.lift_table(tp, col)
        fig = px.bar(lt, x="Decile", y="ChurnRate", title="Share who really churned, by risk decile (1 = riskiest)")
        fig.update_traces(marker_color=config.PRIMARY)
        fig.update_yaxes(tickformat=".0%", title=None)
        show_chart(fig)
        st.caption(f"Overall churn rate in the test period: {tp['Churn_True'].mean():.0%}. "
                   "A recency-only baseline ranks customers almost as well, so most of the signal is simply 'who bought recently'.")


def _cohort_section():
    st.subheader("2. Cohort retention table")
    if not data_loader.exists("cohorts"):
        st.info("cohort_retention.csv is missing. Run build_results.py.")
        return
    c = data_loader.load_csv("cohorts")
    st.caption("Each row = customers whose first purchase was in that month. Each cell = share of them who bought "
               "again n months later. Empty cells have not happened yet.")
    heat = c.set_index("Cohort").drop(columns="Customers")
    heat = heat.iloc[:, : st.slider("Months to show", 3, heat.shape[1], 12)]
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="Blues", zmin=0, zmax=0.5,
                    labels=dict(color="Retained"), title="Share of each cohort that bought again")
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=50, b=10))
    show_chart(fig)
    avg = c[[x for x in ("M1", "M3", "M6", "M12") if x in c.columns]].mean()
    st.write("Average across cohorts: " + " · ".join(f"{k}: {v:.0%}" for k, v in avg.items()))
    st.caption("The first cohort (Dec 2009) is the existing customer base of the shop, so it retains better "
               "than later cohorts. Dec 2011 data is incomplete.")
    with st.expander("Show the table"):
        st.dataframe(c.round(3), hide_index=True)


def _affinity_section():
    st.subheader("3. Products bought together")
    if not data_loader.exists("affinity"):
        st.info("product_affinity.csv is missing. Run build_results.py.")
        return
    a = data_loader.load_csv("affinity")
    n = st.slider("Pairs to show", 5, min(50, len(a)), 15)
    st.caption("Lift above 1 = bought together more often than chance. Use it for bundles and 'you may also like' "
               "emails. Most top pairs are colour or flavour variants of the same item.")
    st.dataframe(a.head(n)[["Product A", "Product B", "Invoices", "Confidence A->B", "Lift"]].round(2), hide_index=True)

    if data_loader.exists("first_order"):
        f = data_loader.load_csv("first_order")
        st.markdown("**Which first-order products are followed by a second order?**")
        overall = float(f["OverallRepeatRate"].iloc[0])
        top, low = f.head(8), f.tail(8)
        c1, c2 = st.columns(2)
        c1.write("Highest repeat rate")
        c1.dataframe(top[["Description", "Customers", "RepeatRate"]].round(2), hide_index=True)
        c2.write("Lowest repeat rate")
        c2.dataframe(low[["Description", "Customers", "RepeatRate"]].round(2), hide_index=True)
        st.caption(f"Average customer places a second order {overall:.0%} of the time. This shows association, not cause: "
                   "seasonal items bought early in the data have had longer to repeat.")


def render():
    page_header("💌 Retention Playbook", "What to do with the churn scores: who to contact, when, with what")
    _roi_section()
    st.divider()
    _cohort_section()
    st.divider()
    _affinity_section()
