"""Page 6 - Retention Playbook: campaign ROI calculator, cohort table, products bought together."""
import plotly.express as px
import streamlit as st

import campaign_panel, config, data_loader, retention_extras
from utils import page_header, show_chart


def _backtest_section():
    tp = data_loader.load_optional_csv("churn_test_pred")
    meta = data_loader.load_meta()
    col = f"proba__{meta['best_model']}"
    if tp is not None and len(tp) >= 10 and col in tp.columns:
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
    months = heat.shape[1]
    if heat.empty:
        st.info("No cohort observations are available.")
        return
    if months > 1:
        count = st.slider("Months to show", 1, months, min(12, months))
        heat = heat.iloc[:, :count]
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
    if a.empty:
        st.info("No product pairs met the minimum invoice count.")
        return
    max_pairs = min(50, len(a))
    n = st.slider("Pairs to show", 1, max_pairs, min(15, max_pairs)) if max_pairs > 1 else 1
    st.caption("Lift above 1 = bought together more often than chance. Use it for bundles and 'you may also like' "
               "emails. Most top pairs are colour or flavour variants of the same item.")
    st.dataframe(a.head(n)[["Product A", "Product B", "Invoices", "Confidence A->B", "Lift"]].round(2), hide_index=True)

    if data_loader.exists("first_order"):
        f = data_loader.load_csv("first_order")
        if f.empty:
            st.info("No first-order products met the minimum customer count.")
            return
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
    campaign_panel.render(data_loader.load_scores())
    _backtest_section()
    st.divider()
    _cohort_section()
    st.divider()
    _affinity_section()
