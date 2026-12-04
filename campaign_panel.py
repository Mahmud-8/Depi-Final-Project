"""Shared campaign controls, estimates and roster for the two dashboard pages."""
import pandas as pd
import streamlit as st

from retention_extras import estimate_campaign_roi, select_campaign_customers
from utils import fmt_money


def render(scores: pd.DataFrame) -> None:
    st.subheader("Retention campaign planner")
    required = {"Customer ID", "ChurnProbability", "Monetary", "TenureDays"}
    if not required.issubset(scores.columns):
        st.info("Campaign inputs are missing. Rebuild the result files.")
        return
    if scores.empty:
        st.info("There are no customers available for this campaign.")
        return

    st.caption("Customers are ranked by churn score × estimated 90-day revenue. "
               "The revenue estimate uses total spend × 90 ÷ the greater of tenure in days and 90.")
    c1, c2, c3, c4 = st.columns(4)
    limit = c1.number_input("Contact limit", 1, len(scores), min(1000, len(scores)),
                            key="campaign_contact_limit")
    cost = c2.number_input("Cost per contact (£)", 0.0, 50.0, 1.0, step=0.5, key="campaign_cost")
    save = c3.slider("Win-back rate", 0, 50, 15, format="%d%%", key="campaign_winback") / 100
    margin = c4.slider("Gross margin", 0, 100, 30, format="%d%%", key="campaign_margin") / 100
    targets = select_campaign_customers(scores, limit)

    discount = st.slider("Discount to compare", 5, 30, 10, step=5, format="%d%%",
                         key="campaign_discount")
    offers = {"Reminder": 0, f"{discount}% discount": discount / 100}
    estimates = {label: estimate_campaign_roi(targets, cost, rate, save, margin)
                 for label, rate in offers.items()}
    st.markdown("**Compare offers for the same customers**")
    st.dataframe(pd.DataFrame([
        {"Offer": label, "Campaign cost": fmt_money(result["cost"]),
         "Estimated net profit": fmt_money(result["net"])}
        for label, result in estimates.items()
    ]), hide_index=True)
    st.caption("Both scenarios use the same assumed win-back rate and gross margin. "
               "Estimated profit includes the cost of discounts used by customers who would buy anyway.")

    offer_type = st.radio("Campaign to export", ["Reminder", "Discount"], horizontal=True,
                          key="campaign_offer")
    offer = "Reminder" if offer_type == "Reminder" else f"{discount}% discount"
    result = estimates[offer]
    a, b, c = st.columns(3)
    a.metric("Customers selected", f"{result['customers']:,}")
    b.metric("Estimated win-backs", f"{result['expected_saved_customers']:.0f}")
    c.metric("Estimated net profit", fmt_money(result["net"]))

    columns = ["Customer ID", "Segment", "ChurnProbability", "Value90", "Priority"]
    roster = result["targets"][[col for col in columns if col in targets]].assign(Offer=offer)
    roster = roster.rename(columns={"ChurnProbability": "Churn score",
                                    "Value90": "Estimated 90-day revenue (£)",
                                    "Priority": "Campaign priority"}).round(4)
    st.dataframe(roster, hide_index=True, height=270)
    st.download_button("Export Campaign CSV", roster.to_csv(index=False),
                       file_name="retention_campaign.csv", mime="text/csv")
