import io
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from churn.data import read_customers, REQUIRED
from churn.model import train_models, predict_customers
from churn.retention import enrich_predictions
from churn.explain import global_importance, local_shap

st.set_page_config(page_title="ChurnGuard | Customer Intelligence",page_icon="📊",layout="wide")
st.markdown("""<style>.block-container{padding-top:2rem;max-width:1450px}[data-testid="stMetric"]{border:1px solid #64748b44;border-radius:16px;padding:16px}h1,h2{letter-spacing:-.03em}</style>""",unsafe_allow_html=True)
st.sidebar.title("ChurnGuard")
st.sidebar.caption("AI-powered customer intelligence")
page=st.sidebar.radio("Workspace",["Overview","Customer Insights","Train & Evaluate","Predictions","Retention Campaigns","Explainability","Data Explorer"])
st.title("Customer Churn Intelligence")
st.caption("Project 13 · Talha Shaikh")
@st.cache_data
def load(blob):
    return read_customers(io.BytesIO(blob))
upload=st.sidebar.file_uploader("Customer CSV",type="csv")
from pathlib import Path
default=Path(__file__).parent/"data"/"telco_churn.csv"
try:
    blob=upload.getvalue() if upload else default.read_bytes() if default.exists() else None
    if blob is None:
        st.info("Upload an IBM Telco Customer Churn CSV, or run python download_data.py to load the default dataset.")
        st.stop()
    df=load(blob)
except Exception as e:
    st.error(str(e))
    st.stop()
import hashlib
key=hashlib.sha256(blob).hexdigest()
if st.session_state.get("dataset")!=key:
    st.session_state["dataset"]=key
    st.session_state.pop("trained",None)
    st.session_state.pop("importance",None)
trained=st.session_state.get("trained")
st.sidebar.success(f"{len(df):,} customers loaded")
def require_model():
    if trained is None:
        st.info("Train a model in Train & Evaluate first.")
        st.stop()
    return trained
def score(data):
    return enrich_predictions(predict_customers(require_model()["model"],data))
def download(data,name):
    st.download_button("Download CSV",data.to_csv(index=False).encode(),name,"text/csv")
if page=="Overview":
    a,b,c,d=st.columns(4)
    a.metric("Customers",f"{len(df):,}")
    b.metric("Historical churn",f"{df.Churn.mean():.1%}" if "Churn" in df else "Unknown")
    c.metric("Average monthly bill",f"${df.MonthlyCharges.mean():.2f}")
    d.metric("Average tenure",f"{df.tenure.mean():.1f} months")
    a,b=st.columns(2)
    mix=df.Contract.fillna("Unknown").value_counts().rename_axis("Contract").reset_index(name="Customers")
    a.plotly_chart(px.pie(mix,names="Contract",values="Customers",hole=.55,title="Contract mix"),use_container_width=True)
    b.plotly_chart(px.histogram(df,x="MonthlyCharges",title="Monthly charges"),use_container_width=True)
    if trained:
        scored=score(df)
        st.subheader("Predicted risk distribution")
        st.bar_chart(scored.RiskCategory.value_counts().reindex(["Low","Medium","High"],fill_value=0))
        st.caption("Scores on historical records are illustrative; use new active customers for campaigns.")
elif page=="Customer Insights":
    if "Churn" not in df:
        st.warning("Historical labels are required.")
        st.stop()
    field=st.selectbox("Segment",["Contract","PaymentMethod","InternetService","TechSupport","PaperlessBilling","SeniorCitizen"])
    group=df.groupby(field,dropna=False).Churn.agg(["size","mean"]).reset_index().rename(columns={"size":"Customers","mean":"Churn rate"})
    st.plotly_chart(px.bar(group,x=field,y="Churn rate",title="Historical churn by segment"),use_container_width=True)
    st.dataframe(group,hide_index=True)
    st.caption("Associations are not causal evidence.")
elif page=="Train & Evaluate":
    st.subheader("Model comparison")
    st.write("60% training, 20% validation, 20% untouched testing. Select by validation F1 and ROC AUC.")
    if st.button("Train all three models",type="primary"):
        try:
            with st.spinner("Training models..."):
                st.session_state["trained"]=train_models(df)
                st.session_state.pop("importance",None)
            st.rerun()
        except Exception as e:
            st.error(str(e))
    if trained:
        st.success("Selected model: "+trained["name"])
        st.dataframe(trained["leaderboard"],hide_index=True)
        cols=st.columns(5)
        for col,(name,value) in zip(cols,trained["metrics"].items()):
            col.metric(name,f"{value:.1%}")
        fig,ax=plt.subplots(figsize=(5,3))
        sns.heatmap(trained["confusion"],annot=True,fmt="d",cmap="Blues",xticklabels=["Stay","Churn"],yticklabels=["Stay","Churn"],ax=ax)
        ax.set(xlabel="Predicted",ylabel="Actual",title="Test confusion matrix")
        st.pyplot(fig)
        plt.close(fig)
elif page=="Predictions":
    require_model()
    new=st.file_uploader("Optional separate customer CSV for inference",type="csv",key="inference")
    try:
        target=load(new.getvalue()) if new else df
        scored=score(target)
    except Exception as e:
        st.error(str(e))
        st.stop()
    a,b,c=st.columns(3)
    for col,risk in zip([a,b,c],["High","Medium","Low"]):
        col.metric(risk,int(scored.RiskCategory.eq(risk).sum()))
    customer=st.selectbox("Customer",scored.customerID.tolist())
    row=scored.loc[scored.customerID.eq(customer)].iloc[0]
    st.metric("Estimated churn probability",f"{row.ChurnProbability:.1%}")
    st.progress(float(row.ChurnProbability))
    st.write("Risk:",row.RiskCategory)
    st.write("Retention triggers:",row.RetentionFactors)
    st.info(row.RetentionAction)
    st.caption("Low <30%, medium 30–<70%, high ≥70%. Probabilities are model estimates, not guarantees.")
    st.dataframe(scored[["customerID","ChurnProbability","RiskCategory","RetentionAction"]],hide_index=True)
    download(scored,"churn_predictions.csv")
elif page=="Retention Campaigns":
    require_model()
    new=st.file_uploader("Optional active-customer CSV",type="csv",key="campaign")
    try:
        target=load(new.getvalue()) if new else df
        if "Churn" in target:
            target=target.loc[target.Churn.eq(0)]
        if target.empty:
            st.warning("No eligible customers.")
            st.stop()
        scored=score(target)
    except Exception as e:
        st.error(str(e))
        st.stop()
    risk=st.multiselect("Risk categories",["High","Medium","Low"],default=["High","Medium"])
    scored=scored.loc[scored.RiskCategory.isin(risk)].sort_values("ChurnProbability",ascending=False)
    cols=["customerID","ChurnProbability","RiskCategory","RetentionFactors","RetentionAction"]
    st.metric("Campaign candidates",len(scored))
    st.dataframe(scored[cols],hide_index=True)
    download(scored[cols],"retention_campaign.csv")
    st.caption("Business rules suggest actions; campaign effectiveness requires controlled testing.")
elif page=="Explainability":
    require_model()
    if st.button("Calculate global importance"):
        with st.spinner("Calculating permutation importance..."):
            st.session_state["importance"]=global_importance(trained)
    if "importance" in st.session_state:
        imp=st.session_state["importance"].head(12)
        st.plotly_chart(px.bar(imp.sort_values("Importance"),x="Importance",y="Feature",orientation="h",title="Test-set feature importance"),use_container_width=True)
    customer=st.selectbox("Explain customer",df.customerID.tolist())
    if st.button("Calculate SHAP"):
        try:
            with st.spinner("Explaining prediction..."):
                result=local_shap(trained,df.loc[df.customerID.eq(customer)].head(1)).head(15)
            st.plotly_chart(px.bar(result,x="Contribution",y="Feature",orientation="h",color="Contribution",title="Local probability contributions"),use_container_width=True)
        except Exception as e:
            st.error(str(e))
    st.caption("Feature contributions explain model behavior, not causal effects.")
else:
    st.dataframe(df,hide_index=True)
    st.subheader("Missing values")
    st.dataframe(df.isna().sum().rename("Missing").reset_index())
    download(df,"cleaned_customers.csv")
