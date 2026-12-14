# Customer Intelligence System: Customer Retention for an Online Retailer

A Streamlit dashboard and an offline ML pipeline built on the **Online Retail II** dataset (UCI). The focus is **customer retention**: which customers are about to stop buying, how much a win-back campaign could earn or lose, and what to offer them. It answers four business questions: where does revenue come from, which customer groups exist, which customers are likely to stop buying in the next 90 days, and what should the retention team do about it.

**Live dashboard:** https://depi-customer-intelligence.streamlit.app

[Project repository](https://github.com/Mahmud-8/Depi-Final-Project)

## Team

DEPI graduation project by Hager Khaled Abdelaati Eltpakh, Bassuony Ahmed Bassuony Atia, Salma Mohamed Mostafa Abu Elsoud and Mahmoud Emad Mohamed Awad.

## Dashboard pages

| Page | What it shows |
|---|---|
| Overview | Revenue, orders, customers, average order value, segment and churn-risk snapshot |
| Sales Analysis | Month filter, top products, top countries |
| Customer Segmentation | RFM + K-Means segments, segment actions, customer lookup |
| Churn Prediction | Label definition, model metrics, Precision@K, and the shared campaign planner |
| Customer Prediction | Score one customer, an uploaded transactions file, or an existing customer ID |
| Retention Playbook | Shared campaign planner and CSV export, risk-decile back-test, cohort retention and product analysis |

## Method in short

1. **Cleaning:** remove duplicates, missing Customer ID / Description, cancelled invoices, non-positive quantity or price, and non-product codes.
2. **Segmentation:** RFM per customer, `log1p` + `StandardScaler`, K-Means with k chosen by silhouette score, rule-based segment names (`segment_rules.py`).
3. **Churn.** The label is no purchase in the next 90 days after a cutoff. Features use purchases before the cutoff. The model is selected by grouped CV F1 on the training snapshots, with grouped CV ROC-AUC as the tie-break. A later holdout measures performance.
4. **Campaign.** Both pages use the same ranked roster. Priority is churn score × estimated 90-day revenue, where revenue is historical spend × 90 ÷ max(tenure days, 90). The planner takes the top K, compares reminder and discount on that roster, and exports the selected offer with the same customers.

## Documents

| Document | What it is |
|---|---|
| [Technical report PDF](docs/Technical_Report.pdf) and [editable Word file](docs/Technical_Report.docx) | Data cleaning, EDA, feature engineering, model evaluation, campaign method and limitations |
| [Non-technical presentation for submission](docs/Business_Presentation.pptx) | 16 main slides with Arabic speaker notes timed for about 16 minutes, covering the business problem, target audience, competitors, proposed solution, campaign method, embedded demo on slide 12, go-to-market, pricing and pilot decision, plus 7 backup slides for questions |
| [Extended presentation](docs/Customer%20Intelligence%20System.pptx) | Includes the technical appendix on data preparation, segmentation and model evaluation |
| [`docs/Retention_Campaign_Demo.mp4`](docs/Retention_Campaign_Demo.mp4) | Silent 1-minute 43-second walkthrough with English captions covering sales, customer groups, campaign budgets, offer comparison and CSV export |
| [`RESULTS.md`](RESULTS.md) | Real numbers from the run on Online Retail II |
| [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) | Project structure and workflow notes (see Appendix A) |

## Results on the real data (Online Retail II, 2009-12 to 2011-12)

Full numbers and caveats: [`RESULTS.md`](RESULTS.md). In short: 5,852 customers, XGBoost churn model F1 0.783 / ROC-AUC 0.796 on the held-out period, against 0.756 / 0.763 for a recency-only baseline. The model helps, but only a little more than "who bought recently".

In the risk-only Precision@K comparison, Recency leads at 200 and 1,000 contacts. XGBoost leads at 500. The campaign roster also considers customer value.

## Run it

```powershell
git clone https://github.com/Mahmud-8/Depi-Final-Project.git
cd Depi-Final-Project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS and Linux, use `.venv/bin/python` for the last two commands. The repository includes result files so the dashboard runs directly after installing dependencies. To rebuild them, download [Online Retail II](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii) and run `python build_results.py path/to/online_retail_II.xlsx` with the environment's Python.

Without the generated result files the app opens a **Dashboard Preview**. Its values are illustrative, not real results.

## Generated result files

Retention add-ons: `cohort_retention.csv`, `product_affinity.csv`, `first_order_products.csv`.

Core: `rfm_kmeans_customers.csv`, `churn_model_pipeline.joblib`, `churn_model_meta.json`, `churn_scores_current_customers.csv`, `sales_kpis.json`, `sales_monthly.csv`, `sales_products.csv`, `sales_countries.csv`.

Optional: `kmeans_model.joblib`, `kmeans_scaler.joblib`, `segment_names.json`, `churn_model_comparison.csv`, `churn_test_predictions.csv`, `churn_label_summary.csv`, `churn_feature_importance.csv`.

Do **not** commit `online_retail_II.xlsx` or `clean_online_retail.csv`. Check customer-level CSV files for identifiers before committing them to a public repository.

## Tests

```bash
pip install pytest
python -m pytest tests -q     # runs on a small synthetic dataset, no real data needed
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Dashboard entry point and preview fallback |
| `demo_dashboard.py` | Preview shown when result files are absent |
| `page_*.py` | The six dashboard pages |
| `campaign_panel.py` | Shared campaign controls, offer comparison, contact preview and CSV export |
| `retention_extras.py` | Cohort table, products bought together, first-order products, campaign ROI, risk-decile back-test |
| `pipeline.py` | Cleaning, RFM, K-Means, churn labels, training, evaluation |
| `segment_rules.py` | The one rule that names K-Means clusters |
| `build_results.py` / `.bat` | Builds the result files from the raw dataset |
| `config.py`, `data_loader.py`, `aggregates.py`, `segments.py`, `predict.py`, `charts.py`, `utils.py` | Supporting modules |
| `tests/` | Smoke tests on synthetic data |
| `docs/` | Technical report, business presentation, project documentation |
| `artifacts/` | Generated result files from the real run |
