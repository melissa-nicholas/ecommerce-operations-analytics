"""Reproducible operational analysis; outputs are generated locally."""
from pathlib import Path
import json
import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
BANDS = ["Early", "On time", "1–3 days", "4–7 days", "8–14 days", "15+ days"]
FEATURES = ["item_count", "seller_count", "merchandise_value", "weight_g",
            "volume_cm3", "local_item_share", "category", "customer_state"]

def load():
    with duckdb.connect(str(ROOT / "dbt_project/ecommerce.duckdb"), read_only=True) as con:
        return con.execute("""
            select * from fct_order_operations
            where purchased >= '2017-01-01' and purchased < '2018-07-01'
        """).fetchdf()

def satisfaction(df):
    d = df[(df.order_status == "delivered") & df.delay_days.notna() & df.review_score.notna()].copy()
    d["poor_review"] = (d.review_score <= 2).astype(int)
    d["delay_band"] = pd.cut(d.delay_days, [-np.inf,-1,0,3,7,14,np.inf], labels=BANDS)
    d["month"] = d.purchased.dt.to_period("M").astype(str)
    for col in ["category","customer_state"]:
        d[col] = d[col].fillna("unknown")
        counts = d[col].value_counts()
        d[col] = d[col].where(d[col].map(counts) >= 100, "other")
    d["log_value"] = np.log1p(d.merchandise_value.clip(lower=0))
    d["log_freight"] = np.log1p(d.freight_value.clip(lower=0))
    summary = d.groupby("delay_band", observed=False).agg(
        orders=("poor_review","size"), poor_rate=("poor_review","mean"), mean_score=("review_score","mean"))
    model = smf.glm("poor_review ~ C(delay_band) + log_value + log_freight + item_count + promised_days + C(category) + C(customer_state) + C(month)",
                    data=d, family=sm.families.Binomial()).fit(cov_type="HC1")
    ci = model.conf_int()
    effects = pd.DataFrame({"odds_ratio":np.exp(model.params), "lower":np.exp(ci[0]), "upper":np.exp(ci[1])})
    effects = effects[effects.index.str.startswith("C(delay_band)")]
    print("Review summary:\n", summary.to_string(), "\nAdjusted odds ratios (early reference), n =", model.nobs, "\n", effects.to_string())
    return summary, effects

def freight(df):
    d = df[df.freight_value.notna() & (df.freight_value >= 0)].copy()
    categorical = ["category","customer_state"]
    numeric = [c for c in FEATURES if c not in categorical]
    for c in categorical:
        d[c] = d[c].fillna("unknown")
    train = d[d.purchased < "2018-01-01"]
    calibration = d[(d.purchased >= "2018-01-01") & (d.purchased < "2018-04-01")]
    test = d[d.purchased >= "2018-04-01"].copy()
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=50), categorical),
                              ("num", "passthrough", numeric)])
    model = make_pipeline(prep, HistGradientBoostingRegressor(loss="absolute_error", random_state=42))
    model.fit(train[FEATURES], train.freight_value)
    cal_pred = np.maximum(0, model.predict(calibration[FEATURES]))
    threshold = float(np.quantile(calibration.freight_value - cal_pred, .95))
    test["expected_freight"] = np.maximum(0, model.predict(test[FEATURES]))
    test["excess_freight"] = test.freight_value - test.expected_freight
    test["flag"] = test.excess_freight > threshold
    baseline = np.full(len(test), train.freight_value.median())
    print("Freight n train/cal/test:",len(train),len(calibration),len(test))
    print("Freight baseline MAE:",mean_absolute_error(test.freight_value,baseline),
          "model MAE:",mean_absolute_error(test.freight_value,test.expected_freight),
          "R2:",r2_score(test.freight_value,test.expected_freight))
    print("Calibration residual threshold:",threshold,"test flagged share:",test.flag.mean())
    metrics = {"threshold": threshold, "baseline_mae": float(mean_absolute_error(test.freight_value, baseline)), "mae": float(mean_absolute_error(test.freight_value,test.expected_freight)), "r2": float(r2_score(test.freight_value,test.expected_freight))}
    return test, metrics

def main():
    df = load()
    assert df.order_id.is_unique
    summary, effects = satisfaction(df)
    test, metrics = freight(df)
    out = ROOT / "outputs" / "operations"
    out.mkdir(parents=True, exist_ok=True)
    (out / "freight_metrics.json").write_text(json.dumps(metrics, indent=2))
    summary.to_csv(out / "review_summary.csv")
    effects.to_csv(out / "review_adjusted.csv")
    test[["order_id","purchased","category","customer_state","freight_value","expected_freight","excess_freight","flag"]].to_csv(out / "freight_benchmark.csv", index=False)

if __name__ == "__main__":
    main()
