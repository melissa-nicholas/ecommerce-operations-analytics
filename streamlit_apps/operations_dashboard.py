from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="E-commerce Operations", layout="wide")
st.title("E-commerce Operations & Customer Experience")
root = Path(__file__).resolve().parents[1] / "outputs" / "operations"
if not all((root / f).exists() for f in ["review_summary.csv","review_adjusted.csv","freight_benchmark.csv","freight_metrics.json"]):
    st.error("Run python analysis/operations.py after dbt build to generate results.")
    st.stop()
reviews = pd.read_csv(root / "review_summary.csv")
effects = pd.read_csv(root / "review_adjusted.csv", index_col=0)
freight = pd.read_csv(root / "freight_benchmark.csv")
metrics = json.loads((root / "freight_metrics.json").read_text())
def polish(fig, height=330):
    return fig.update_layout(height=height, margin=dict(l=12,r=12,t=35,b=12), showlegend=False)

a,b = st.tabs(["Delivery & satisfaction","Freight benchmarking"])
with a:
    st.subheader("Delivery delays and poor reviews")
    st.caption("Delivered orders with reviews, Jan 2017–Jun 2018. Poor review: average order review score ≤ 2.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Reviewed orders",f"{reviews.orders.sum():,}")
    c2.metric("Overall poor review rate",f"{(reviews.poor_rate*reviews.orders).sum()/reviews.orders.sum():.1%}")
    c3.metric("Poor reviews: 4–7 days late",f"{reviews.loc[reviews.delay_band == '4–7 days','poor_rate'].iloc[0]:.1%}")
    left,right = st.columns(2)
    reviews["label"] = reviews.poor_rate.map(lambda x: f"{x:.1%}")
    reviews["timing"] = reviews.delay_band.map(lambda x: "Early / on time" if x in ["Early","On time"] else "Late")
    chart = px.bar(reviews,x="delay_band",y="poor_rate",text="label",color="timing",color_discrete_map={"Early / on time":"#397f83","Late":"#c47b43"},hover_data=["orders","mean_score"],labels={"delay_band":"Delivery timing","poor_rate":"Poor review rate"},title="Observed poor review rates")
    left.plotly_chart(polish(chart.update_yaxes(tickformat=".0%",range=[0,1]).update_traces(textposition="outside")),use_container_width=True)
    effects["timing"] = effects.index.str.extract(r"\[T\.(.*)\]",expand=False)
    effects["plus"] = effects.upper-effects.odds_ratio
    effects["minus"] = effects.odds_ratio-effects.lower
    fig = px.scatter(effects,x="odds_ratio",y="timing",error_x="plus",error_x_minus="minus",labels={"odds_ratio":"Adjusted odds ratio","timing":"Delivery timing"})
    fig.add_vline(x=1,line_dash="dash")
    fig.update_xaxes(type="log",tickvals=[1,2,5,10,20,50],ticktext=["1×","2×","5×","10×","20×","50×"])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Adjusted odds ratios (95% CI)")
    right.plotly_chart(polish(fig),use_container_width=True)
    st.markdown("**Operational takeaway:** Poor reviews rise sharply after three days of delay; investigate proactive customer support before delays escalate.")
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
        left,right = st.columns(2)
        hist = px.histogram(d,x="excess_freight",nbins=100,title="Freight residual distribution",labels={"excess_freight":"Actual minus expected (BRL)"})
        # Threshold is fixed by the calibration period, not by the current filter.
        hist.add_vline(x=metrics['threshold'],line_dash="dash",line_color="#c47b43",annotation_text="Review threshold")
        left.plotly_chart(polish(hist),use_container_width=True)
        scatter = px.scatter(d,x="expected_freight",y="freight_value",color="flag",color_discrete_map={False:"#397f83",True:"#c47b43"},opacity=.45,title="Actual vs. expected freight",labels={"expected_freight":"Expected (BRL)","freight_value":"Actual (BRL)"})
        limit = max(d.expected_freight.max(),d.freight_value.max())
        scatter.add_shape(type="line",x0=0,y0=0,x1=limit,y1=limit,line=dict(dash="dash",color="gray"))
        right.plotly_chart(polish(scatter).update_layout(showlegend=True,legend_title_text="Flagged for review"),use_container_width=True)
        by_state = d.groupby("customer_state").flag.agg(["mean","size"]).reset_index()
        by_state = by_state[by_state["size"] >= 30].sort_values("mean",ascending=False)
        st.plotly_chart(polish(px.bar(by_state,x="customer_state",y="mean",hover_data=["size"],title="Flag rate by state (at least 30 orders)",labels={"mean":"Flag rate","customer_state":"State"}).update_yaxes(tickformat=".0%"),260),use_container_width=True)
        st.caption(f"Full test set: baseline MAE {metrics['baseline_mae']:.2f} BRL; model MAE {metrics['mae']:.2f} BRL; R² {metrics['r2']:.3f}. Filtered metrics above are descriptive.")
        st.caption("High regional flag rates may reflect systematic model underprediction or regional cost differences; investigate calibration before acting on individual flags.")
        flagged = d[d.flag].sort_values("excess_freight",ascending=False)
        st.subheader("Orders prioritized for review")
        display = flagged.drop(columns="flag").head(100).copy()
        display["category"] = display.category.str.replace("_"," ").str.title()
        st.dataframe(display,hide_index=True,use_container_width=True,column_config={
            "order_id":"Order ID","purchased":"Purchase date","category":"Product category (Portuguese)","customer_state":"State",
            "freight_value":st.column_config.NumberColumn("Actual freight",format="R$ %.2f"),
            "expected_freight":st.column_config.NumberColumn("Expected freight",format="R$ %.2f"),
            "excess_freight":st.column_config.NumberColumn("Excess freight",format="R$ %.2f")})
        st.download_button("Download flagged orders",flagged.to_csv(index=False),"flagged_orders.csv","text/csv")
        st.caption("Flags identify unusual quoted freight costs, not confirmed overcharges.")
