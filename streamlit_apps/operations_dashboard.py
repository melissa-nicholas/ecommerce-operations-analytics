from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="E-commerce Operations", layout="wide")
st.title("E-commerce Operations & Customer Experience")
root = Path(__file__).resolve().parents[1] / "outputs" / "operations"
if not all((root / f).exists() for f in ["review_summary.csv","review_adjusted.csv","freight_benchmark.csv"]):
    st.error("Run python analysis/operations.py after dbt build to generate results.")
    st.stop()
reviews = pd.read_csv(root / "review_summary.csv")
effects = pd.read_csv(root / "review_adjusted.csv", index_col=0)
freight = pd.read_csv(root / "freight_benchmark.csv")
a,b = st.tabs(["Delivery & satisfaction","Freight benchmarking"])
with a:
    st.subheader("Delivery delays and poor reviews")
    st.caption("Delivered orders with reviews, Jan 2017–Jun 2018. Poor review: average order review score ≤ 2.")
    st.plotly_chart(px.bar(reviews,x="delay_band",y="poor_rate",hover_data=["orders","mean_score"],labels={"delay_band":"Delivery timing","poor_rate":"Poor review rate"}).update_yaxes(tickformat=".0%"),use_container_width=True)
    effects["timing"] = effects.index.str.extract(r"\[T\.(.*)\]",expand=False)
    effects["plus"] = effects.upper-effects.odds_ratio
    effects["minus"] = effects.odds_ratio-effects.lower
    fig = px.scatter(effects,x="odds_ratio",y="timing",error_x="plus",error_x_minus="minus",labels={"odds_ratio":"Adjusted odds ratio","timing":"Delivery timing"})
    fig.add_vline(x=1,line_dash="dash")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("95% robust confidence intervals; early delivery reference. Adjusted for measured order characteristics, geography and seasonality. Observational, not causal.")
with b:
    st.subheader("Out-of-time freight benchmark")
    st.caption("Apr–Jun 2018 test orders; flags use a threshold fixed in Jan–Mar 2018.")
    states = st.multiselect("Customer state",sorted(freight.customer_state.dropna().unique()))
    d = freight[freight.customer_state.isin(states)] if states else freight
    if d.empty:
        st.info("No orders match the selection.")
    else:
        c1,c2,c3 = st.columns(3)
        c1.metric("Orders",f"{len(d):,}")
        c2.metric("Mean absolute error",f"R$ {(d.excess_freight.abs().mean()):.2f}")
        c3.metric("Flagged for review",f"{d.flag.mean():.1%}")
        st.plotly_chart(px.histogram(d,x="excess_freight",nbins=80,labels={"excess_freight":"Actual minus expected freight (BRL)"}),use_container_width=True)
        flagged = d[d.flag].sort_values("excess_freight",ascending=False)
        st.dataframe(flagged.head(100),hide_index=True,use_container_width=True)
        st.download_button("Download flagged orders",flagged.to_csv(index=False),"flagged_orders.csv","text/csv")
        st.caption("Flags identify unusual quoted freight costs, not confirmed overcharges.")
