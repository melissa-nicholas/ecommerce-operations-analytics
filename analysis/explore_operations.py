from pathlib import Path
import duckdb
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, mean_absolute_error, r2_score

root = Path(__file__).resolve().parents[1]
with duckdb.connect(str(root / "dbt_project/ecommerce.duckdb"), read_only=True) as con:
    df = con.execute("""
    with items as (
      select i.order_id, count(*) as items, count(distinct i.seller_id) as sellers,
             sum(i.price) as price, sum(i.freight) as freight,
             sum(p.weight_g) as weight, sum(p.length_cm*p.width_cm*p.height_cm) as volume,
             min(s.state) as seller_state, min(i.seller_id) as seller_id
      from stg_order_items_olist i
      left join stg_products_olist p using(product_id)
      left join stg_sellers_olist s using(seller_id)
      group by i.order_id
    ), reviews as (
      select order_id, avg(review_score) as score from stg_order_reviews_olist group by order_id
    )
    select o.order_id, o.order_purchase_ts as purchased, o.order_status,
      date_diff('day', o.order_purchase_ts::date, o.estimated_delivery_date) as promised_days,
      date_diff('day', o.estimated_delivery_date, o.delivered_customer_ts::date) as delay,
      c.state as customer_state, i.*, r.score
    from stg_orders_olist o join items i using(order_id)
    join dim_customers c using(customer_id)
    left join reviews r using(order_id)
    where o.order_purchase_ts >= '2017-01-01' and o.order_purchase_ts < '2018-07-01'
    """).fetchdf()
df["late"] = df.delay > 0
df["poor_review"] = df.score <= 2
df["same_state"] = (df.customer_state == df.seller_state).astype(int)
df["month"] = df.purchased.dt.month
delivered = df[(df.order_status == "delivered") & df.delay.notna()].copy()
print("Delivered orders:", len(delivered), "late rate:", delivered.late.mean())
reviewed = delivered[delivered.score.notna()].copy()
reviewed["delay_band"] = pd.cut(reviewed.delay, [-np.inf,-1,0,3,7,14,np.inf])
print("Review outcomes by delivery delay:")
print(reviewed.groupby("delay_band", observed=True).agg(n=("score","size"), mean_score=("score","mean"), poor_rate=("poor_review","mean")).to_string())
features = ["items","sellers","price","weight","volume","promised_days","same_state","month"]
def screen(data, target, classification):
    train = data[data.purchased < "2018-01-01"]
    test = data[data.purchased >= "2018-04-01"]
    x = features
    model = HistGradientBoostingClassifier(random_state=42) if classification else HistGradientBoostingRegressor(random_state=42)
    model.fit(train[x], train[target])
    if classification:
        p = model.predict_proba(test[x])[:,1]
        print(target, "n", len(test), "prevalence", test[target].mean(), "AUC", roc_auc_score(test[target],p), "AP", average_precision_score(test[target],p))
    else:
        p = model.predict(test[x])
        print(target, "n", len(test), "baseline MAE", mean_absolute_error(test[target],np.full(len(test),train[target].median())), "MAE",mean_absolute_error(test[target],p),"R2",r2_score(test[target],p))
    return model
screen(delivered,"late",True)
screen(reviewed,"poor_review",True)
screen(df[df.freight.notna()],"freight",False)
single = delivered[delivered.sellers == 1]
train = single[single.purchased < "2018-01-01"]
test = single[single.purchased >= "2018-04-01"]
rates = train.groupby("seller_id").late.agg(["size","mean"]).join(test.groupby("seller_id").late.agg(["size","mean"]),lsuffix="_train",rsuffix="_test").dropna()
rates = rates[(rates.size_train >= 30)&(rates.size_test >= 30)]
print("Seller stability (unadjusted, single-seller orders):",len(rates),"Spearman",rates.mean_train.corr(rates.mean_test,method="spearman"))
