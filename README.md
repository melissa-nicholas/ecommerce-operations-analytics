# E-commerce Operations & Customer Experience Analytics

An end-to-end analytics engineering case study using the public [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). The project connects dimensional modeling, applied statistics and operational benchmarking to two questions: how delivery reliability relates to customer satisfaction, and which orders have unusually high freight costs.

## Findings

### Delivery reliability and customer experience

Among 83,112 delivered orders with reviews, poor review rates rise from 9.4% for early deliveries to 67.6% for deliveries 4–7 days late and 80.8% for deliveries 8–14 days late. Poor reviews are defined as an average order review score of 2 or below.

A logistic regression adjusts for order value, freight, item count, promised delivery time, product category, customer state and purchase month. Robust 95% confidence intervals:

| Delivery timing | Adjusted odds ratio | 95% CI |
|---|---:|---:|
| Early | 1 (reference) | — |
| On time | 1.65 | 1.36–1.99 |
| 1–3 days late | 5.21 | 4.65–5.83 |
| 4–7 days late | 21.65 | 19.31–24.26 |
| 8–14 days late | 42.93 | 37.25–49.48 |
| 15+ days late | 35.72 | 31.01–41.14 |

These observational associations are not causal estimates. Review selection, unmeasured confounding and repeated customers may affect inference. The results motivate investigating proactive interventions for delayed orders.

### Freight benchmarking

A histogram gradient boosting model estimates order-level freight in BRL using product dimensions, weight, merchandise value, item and seller counts, category and geography. No review or actual delivery outcomes enter the model. Historical catalog attributes are assumed available at order time; the dataset does not provide versioned catalog snapshots.

| Metric | Result |
|---|---:|
| Training median baseline MAE | R$11.48 |
| Model MAE | R$6.74 |
| Test R² | 0.601 |
| MAE improvement | 41.3% |
| Test orders | 19,947 |

Train on 2017 orders, calibrate on Jan–Mar 2018 and test on Apr–Jun 2018. The 95th percentile of calibration residuals establishes a fixed R$14.90 excess freight threshold. 8.43% of test orders are flagged, versus approximately 5% in calibration. This may indicate changing cost distributions or model error; flags are review candidates, not evidence of overcharging.

## Dashboard

### Delivery and customer satisfaction

![Delivery satisfaction dashboard](https://github.com/user-attachments/assets/c38f428f-c2d5-445f-8137-8aae4727a692)

### Freight benchmarking and operational review

![Freight diagnostics](https://github.com/user-attachments/assets/4cab53e2-139d-43d4-9e5c-1856da3c3c38)

![Regional flag rates and review queue](https://github.com/user-attachments/assets/d572d182-a682-482a-b797-70dea6032f79)

## Architecture

```mermaid
flowchart LR
  A[Public CSV seeds] --> B[dbt staging]
  B --> C[Dimensions and facts]
  C --> D[fct_order_operations]
  D --> E[Statistical analysis]
  D --> F[Freight benchmark]
  E --> G[Streamlit dashboard]
  F --> G
```

The operational fact has one row per order with items. Item and review aggregations precede joins to prevent fanout. dbt tests validate order grain and required fields. DuckDB provides local reproducibility; GitHub Actions builds the warehouse and runs the analysis.

## Run locally

Python 3.11 recommended.

```bash
git clone https://github.com/melissa-nicholas/ecommerce-subscription-analytics.git
cd ecommerce-subscription-analytics
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd dbt_project
dbt build --profiles-dir .
cd ..
python analysis/operations.py
streamlit run streamlit_apps/operations_dashboard.py
```

The large geolocation CSV is optional. To enable its staging model, download it into dbt_project/seeds/olist/ and run dbt build with --vars '{include_geolocation: true}' from dbt_project.

## Earlier explorations

The separate [Customer Personality dataset](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) supports an exploratory inactivity proxy dashboard, not observed subscription churn. The operational screening script records alternative modeling directions; forward customer value prediction did not outperform a simple baseline on RMSE and was not pursued.

## Author

**Melissa Nicholas**  
Senior Analytics Engineer | Applied Statistician | Data Nerd & Systems Thinker  
[Connect on LinkedIn](https://www.linkedin.com/in/melissa-c-nicholas/)
