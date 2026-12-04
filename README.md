# Customer Intelligence System: Customer Retention for an Online Retailer

A Streamlit dashboard and an offline ML pipeline built on the **Online Retail II** dataset (UCI). The focus is **customer retention**: which customers are about to stop buying, how much a win-back campaign could earn or lose, and what to offer them. It answers four business questions: where does revenue come from, which customer groups exist, which customers are likely to stop buying in the next 90 days, and what should the retention team do about it.

## Dashboard pages

| Page | What it shows |
|---|---|
| Overview | Revenue, orders, customers, average order value, segment and churn-risk snapshot |
| Sales Analysis | Month filter, top products, top countries |
| Customer Segmentation | RFM + K-Means segments, segment actions, customer lookup |
| Churn Prediction | Label definition, metrics, ROC / confusion matrix, model comparison, retention priority list |
| Customer Prediction | Score one customer, an uploaded transactions file, or an existing customer ID |
| Retention Playbook | Campaign ROI calculator (with discount sensitivity), back-test by risk decile, monthly cohort retention table, products bought together, first-order products that lead to a second order |

## Method in short

1. **Cleaning:** remove duplicates, missing Customer ID / Description, cancelled invoices, non-positive quantity or price, and non-product codes.
2. **Segmentation:** RFM per customer, `log1p` + `StandardScaler`, K-Means with k chosen by silhouette score, rule-based segment names (`segment_rules.py`).
3. **Churn:** label = no purchase in the next 90 days after a cutoff. Features use only data before the cutoff. Four training snapshots, one later test cutoff, grouped cross-validation, best model chosen by cross-validated F1.

## Documents

| Document | What it is |
|---|---|
| [`docs/Technical_Report.pdf`](docs/Technical_Report.pdf) (also `.docx`) | Technical report: problem, data cleaning, EDA, features, models, evaluation, challenges, limitations, future work |
| [`docs/Customer Intelligence System.pptx`](docs/Customer%20Intelligence%20System.pptx) | Business presentation: problem, target audience, solution, ROI, limitations, future works |
| [`RESULTS.md`](RESULTS.md) | Real numbers from the run on Online Retail II |
| [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) | Project structure and workflow notes (see Appendix A) |

## Results on the real data (Online Retail II, 2009-12 to 2011-12)

Full numbers and caveats: [`RESULTS.md`](RESULTS.md). In short: 5,852 customers, XGBoost churn model F1 0.783 / ROC-AUC 0.796 on the held-out period, against 0.756 / 0.763 for a recency-only baseline. The model helps, but only a little more than "who bought recently".

## Run it

```bash
pip install -r requirements.txt
python build_results.py path/to/online_retail_II.xlsx   # builds the result files (Windows: build_results.bat)
streamlit run app.py                                    # Windows: run_app.bat
```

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
| `retention_extras.py` | Cohort table, products bought together, first-order products, campaign ROI, risk-decile back-test |
| `pipeline.py` | Cleaning, RFM, K-Means, churn labels, training, evaluation |
| `segment_rules.py` | The one rule that names K-Means clusters |
| `build_results.py` / `.bat` | Builds the result files from the raw dataset |
| `config.py`, `data_loader.py`, `aggregates.py`, `segments.py`, `predict.py`, `charts.py`, `utils.py` | Supporting modules |
| `tests/` | Smoke tests on synthetic data |
| `docs/` | Technical report, business presentation, project documentation |
| `artifacts/` | Generated result files from the real run |
