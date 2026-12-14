# Bank Customer Churn and Retention Planning

**Gidion Depari** · [LinkedIn](https://www.linkedin.com/in/gidion2) · [GitHub](https://github.com/Gidion123)

How many customers should a bank contact when its retention team has limited capacity? This project uses XGBoost to rank customers by churn risk and compares outreach policies on a held-out test set. In the original experiment, contacting the highest-scoring 30% of customers reached **228 of the 306 customers who churned**.

![Streamlit dashboard showing the share of churners reached at three contact quotas, alongside held-out evaluation metrics](docs/images/overview.png)

## What the experiment found

The dataset contains 10,000 bank customers. The notebook uses stratified training, validation and test partitions. The test set contains 1,500 customers, 306 of whom churned. Precision–recall AUC was the primary ranking metric because churners accounted for roughly one fifth of the data. The calibrated model achieved a **test PR-AUC of 0.697**, against a test-set prevalence of 0.204. [Original experiment notebook](notebook/churn_experiment.ipynb.ipynb)

| Outreach policy | Customers contacted | Churners reached | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Top 10% by score | 150 | 124 | 40.5% | 82.7% |
| Top 20% by score | 300 | 188 | 61.4% | 62.7% |
| Top 30% by score | 450 | 228 | 74.5% | 50.7% |

The notebook also evaluated a cost-based policy. Its assumptions were IDR 300,000 per contact and IDR 1,500,000 in expected retained value per actual churner contacted. Those assumptions yield a break-even probability of **0.20**. Applied to the calibrated test scores, this policy selected 451 customers and produced an **estimated** net benefit of IDR 206.7 million. The benefit is a scenario estimate. Measuring realized savings would require campaign outcomes.

## Try the Streamlit app

From this project directory, create a dedicated environment once. The requirements pin **XGBoost 3.2.0**, the version recorded in the serialized model.

```bash
conda create -n portfolio-churn python=3.11 pip -y
conda activate portfolio-churn
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open **Score customers**, choose **Use sample data**, then select **Run predictions**. Adjust the contact quota to see how the workload changes. To score your own file, choose **Upload CSV** and use **Download CSV template** for the required headers.

| CSV field | Expected input |
| --- | --- |
| `country`, `gender` | Use France, Germany or Spain for country and Female or Male for gender. The importer normalizes capitalization and surrounding spaces. |
| `age`, `balance` | Enter a whole age from 18 to 120 and a finite, nonnegative balance. Zero is valid. |
| `products_number`, `active_member` | Product count from 1 to 4 and membership status (1 for active, 0 for inactive). |
| `customer_id`, `churn` | Optional identifier and observed outcome (1 for left, 0 for stayed). Observed outcomes enable the cumulative gain chart. |

![Histogram of scores for the bundled customer data, with the dashboard’s selected contact cutoff marked by a dashed line](docs/images/score-distribution.png)

The saved pipeline applies feature engineering and returns the XGBoost score **before isotonic calibration**. Use the quota control to explore rankings. The notebook’s 0.20 policy and test metrics apply to its calibrated evaluation. Scoring the bundled 10,000 rows in the app is a demonstration on the source dataset.

### Reading the priority list

**Download priority list (CSV)** exports every scored customer to `churn_priorities.csv`. Filter `prediction` to `Churn` to obtain the selected contacts. The cutoff uses `churn_score`, while the list is sorted by `expected_retained_value_idr`, which also accounts for balance and the assumed retention rate. The `risk_factors` column summarizes rule-based patterns from the study. Individual SHAP explanations are available in the original research notebook.

## Research files

| File | Contents |
| --- | --- |
| [Experiment notebook](notebook/churn_experiment.ipynb.ipynb) | Feature engineering, model selection, calibration, held-out evaluation and retention economics, with the original cell outputs. |
| [Exported pipeline](model/customer_churn_xgboost_pipeline_v1.joblib) | Fitted XGBoost model and feature contract used by the app. |
| [Bank Customer Churn Dataset](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset) | Public source for the 10,000-row demo in `data/raw/`. |

The notebook writes the customer priority list to `data/predictions/priority_customers.csv`. Git excludes these generated results.

To explore the notebook, activate `portfolio-churn` and run these commands from the project directory.

```bash
python -m pip install -r requirements-research.txt
python -m jupyterlab notebook/churn_experiment.ipynb.ipynb
```

Notebook SHA-256: `e2a0265f0349668df4096907e777680c8ebbb27b29081ce25d66b67b7311dd29`.

## Code organization and tests

[`app.py`](app.py) configures the page and connects the tabs. The [`ui/`](ui/) package owns Streamlit widgets, session state and charts. The [`lib/`](lib/) package can run without a Streamlit session.

- [CSV validation](lib/customers.py) validates uploaded rows. [Model loading and encoding](lib/model.py) reproduce the feature names and order expected by the saved XGBoost pipeline.
- [Scoring](lib/churn.py) ranks customers by estimated retained value. [Campaign policy](lib/campaign.py) applies a quota or score threshold to the same batch without running inference again.
- [Segment analysis](lib/segments.py) groups observed outcomes and predicted scores for the dashboard.

Run the [test suite](tests/) from the project directory with the app environment active.

```bash
python -m unittest discover -s tests -v
```

The tests cover CSV validation, the saved pipeline, tied scores, gain and ROI calculations. Streamlit tests score the bundled dataset, adjust campaign settings and check that changing the data source clears previous results.
