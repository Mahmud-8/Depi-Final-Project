# Results on the real Online Retail II data

Run: `python build_results.py online_retail_II.xlsx` (fast mode, reduced grid search). Source file: UCI Machine Learning Repository, Online Retail II (two sheets, 1,067,371 rows). Run date: 4 Dec 2026.

## Cleaning

| Step | Rows left |
|---|---|
| Raw (both sheets) | 1,067,371 |
| Remove exact duplicates | 1,033,036 |
| Remove missing Customer ID or Description | 797,885 |
| Remove cancelled invoices (start with C) | 779,495 |
| Remove Quantity <= 0 or Price <= 0 | 779,425 |
| Remove non-product codes (postage, fees, samples...) | 776,596 |

23% of raw rows have no Customer ID. They are dropped because churn needs a customer.

## Business numbers (cleaned data, 1 Dec 2009 to 9 Dec 2011)

- Revenue £17.07M, 36,594 orders, 5,852 customers, average order £466.
- 27.6% of customers bought only once.
- UK = £14.29M (84% of revenue). Ireland shows £587k from only 3 customers, and Netherlands £550k from 22: wholesale accounts, not consumers.
- December 2011 is incomplete (data ends 9 Dec).

## Segments (K-Means on log RFM, k = 4 chosen by silhouette)

| Segment | Customers | Avg recency (days) | Avg orders | Avg spend | Share of revenue |
|---|---|---|---|---|---|
| Champions | 1,182 (20%) | 28 | 19.2 | £10,590 | 73% |
| At Risk | 1,455 | 227 | 5.1 | £1,978 | 17% |
| New / Promising | 1,246 | 28 | 3.0 | £841 | 6% |
| Lost / Hibernating | 1,969 | 393 | 1.4 | £317 | 4% |

One fifth of the customers bring almost three quarters of the revenue.

## Churn model (churn = no purchase in the next 90 days)

Train: 4 snapshots (15 Mar to 13 Jun 2011), 19,146 rows, 65.9% churn. Test: cutoff 11 Sep 2011, 5,256 customers, 56.4% churn. Model chosen by cross-validated F1 on training data only.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (recency only) | 0.700 | 0.699 | 0.823 | 0.756 | 0.763 |
| Logistic Regression | 0.724 | 0.739 | 0.790 | 0.763 | 0.789 |
| Decision Tree | 0.723 | 0.711 | 0.858 | 0.778 | 0.771 |
| Random Forest | 0.735 | 0.721 | 0.866 | 0.786 | 0.791 |
| **XGBoost (selected)** | 0.716 | 0.689 | 0.907 | 0.783 | 0.796 |

## Precision@K on the held-out period

The test cutoff was 11 September 2011 (5,256 customers). Each model ranks the same population by its risk score in descending order. Score ties preserve the order in the saved holdout file. Precision@K is the share of the first K customers who made no purchase within 90 days.

| Contact limit | XGBoost | Recency baseline |
|---:|---:|---:|
| 200 | 92.0% (184/200) | 93.5% (187/200) |
| 500 | 91.2% (456/500) | 90.6% (453/500) |
| 1,000 | 87.1% (871/1,000) | 87.9% (879/1,000) |

Recency leads at 200 and 1,000, while XGBoost leads at 500. This evaluates risk-only rankings. The deployed planner also uses estimated customer value, and its campaign economics are simulated.

## Limitations and interpretation

1. **The ML model beats the recency-only baseline by little**: +0.027 F1, +0.033 ROC-AUC. Most of the signal is "how recently did they buy". Frequency is the most important feature in XGBoost (41%), then one-time-buyer flag (17%).
2. **Accuracy is weak against the obvious guess**: always predicting "churn" gives 56.4% accuracy on the test period; the model gives 71.6%.
3. **The 0.5 threshold flags too many.** Recall is high (0.91) but precision 0.69, and 3,231 of 5,852 customers (55%) are scored High risk today. A real campaign should rank by risk x value and contact the top slice, not everyone flagged.
4. **Random Forest has the best test F1 (0.786)** but XGBoost was selected by cross-validation, as the code is designed to do. The difference is 0.003 and not meaningful. Random Forest overfits more (train F1 0.90).
5. **Churn rate changes between periods** (66% in training, 56% in test), so seasonality matters. The test window (Sep to Dec 2011) includes the Christmas peak.
6. **Ranking works**: in the test period the riskiest decile churned 91% of the time and the safest decile 6%. The recency-only baseline gets almost the same top decile (90.5%).
7. **Campaign ROI depends on assumptions, mainly the discount.** With a reminder email with no discount, 15% win-back, 30% margin and £1 per contact, contacting the top 1,000 customers by (churn probability x value) gives roughly +£23.7k. With a 10% discount for everyone contacted it turns negative (about -£64k), because customers who would have stayed also use the discount. The win-back rate is an assumption, not measured from this data.
8. Models were trained in fast mode (smaller grid). `python build_results.py --full` runs the full grid and may change the numbers slightly.
9. Cohort retention: most monthly cohorts have 14 to 27% of customers buying again in month 1 (21% average); the first cohort (Dec 2009) is the existing customer base and retains better.
10. This is a historical analysis on a UK gift wholesaler's data. Nothing was tested on live customers.
