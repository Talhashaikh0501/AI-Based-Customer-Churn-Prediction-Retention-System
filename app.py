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
from churn.storage import save_model, load_model, delete_model
from churn.ui import theme, hero, manual_customer, risk_chart, prediction_card

st.set_page_config(page_title="ChurnGuard | Customer Intelligence",page_icon="📊",layout="wide")
theme()
st.sidebar.title("ChurnGuard")
st.sidebar.caption("AI-powered customer intelligence")
page=st.sidebar.radio("Workspace",["Overview","Customer Insights","Train & Evaluate","Predictions","Individual Prediction","Retention Campaigns","Explainability","Data Explorer"])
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
    st.session_state.pop("manual_result",None)
    st.session_state.pop("save_warning",None)
    try:
        restored=load_model(key)
        if restored is not None:
            st.session_state["trained"]=restored
    except Exception:
        st.sidebar.warning("Saved model could not be restored. Please retrain.")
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
    hero("Retention command center","Understand customer behavior and prioritize proactive outreach.")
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
        active=scored.loc[scored.Churn.eq(0)] if "Churn" in scored else scored
        high=active.loc[active.RiskCategory.eq("High")]
        a,b,c=st.columns(3)
        a.metric("High-risk active customers",len(high))
        b.metric("Expected churn count (estimate)",f"{active.ChurnProbability.sum():.1f}")
        c.metric("High-risk monthly billing",f"${high.MonthlyCharges.sum():,.2f}")
        st.plotly_chart(risk_chart(scored),use_container_width=True)
        st.caption("Billing exposure is not a forecast of lost revenue.")
        st.caption("Scores on historical records are illustrative; use new active customers for campaigns.")
elif page=="Customer Insights":
    if "Churn" not in df:
        st.warning("Historical labels are required.")
        st.stop()
    field=st.selectbox("Segment",["Contract","PaymentMethod","InternetService","TechSupport","PaperlessBilling","SeniorCitizen"])
    group=df.groupby(field,dropna=False).Churn.agg(["size","mean"]).reset_index().rename(columns={"size":"Customers","mean":"Churn rate"})
    st.plotly_chart(px.bar(group,x=field,y="Churn rate",title="Historical churn by segment"),use_container_width=True)
    st.dataframe(group,hide_index=True)
    left,right=st.columns(2)
    left.plotly_chart(px.histogram(df,x="tenure",color=df.Churn.map({0:"Stayed",1:"Churned"}),barmode="overlay",title="Subscription tenure by outcome"),use_container_width=True)
    right.plotly_chart(px.box(df,x=df.Churn.map({0:"Stayed",1:"Churned"}),y="MonthlyCharges",title="Monthly charges by outcome"),use_container_width=True)
    download(group,"customer_segment_report.csv")
    st.caption("Associations are not causal evidence.")
elif page=="Train & Evaluate":
    st.subheader("Model comparison")
    st.write("60% training, 20% validation, 20% untouched testing. Select by validation F1 and ROC AUC.")
    if st.button("Train all three models",type="primary"):
        try:
            with st.spinner("Training models..."):
                st.session_state["trained"]=train_models(df)
                st.session_state.pop("importance",None)
                st.session_state.pop("manual_result",None)
                st.session_state.pop("save_warning",None)
                try:
                    save_model(key,st.session_state["trained"])
                except Exception as exc:
                    st.session_state["save_warning"]=str(exc)
            st.rerun()
        except Exception as e:
            st.error(str(e))
    if trained:
        st.success("Selected model: "+trained["name"])
        if st.session_state.get("save_warning"):
            st.warning("Model could not be saved: "+st.session_state["save_warning"])
        if st.button("Delete saved model and reset"):
            delete_model(key)
            for k in ["trained","importance","manual_result","save_warning"]:
                st.session_state.pop(k,None)
            st.rerun()
        from sklearn.metrics import roc_curve, precision_recall_curve
        probs=trained["model"].predict_proba(trained["test_X"])[:,1]
        fpr,tpr,_=roc_curve(trained["test_y"],probs)
        precision,recall,_=precision_recall_curve(trained["test_y"],probs)
        left,right=st.columns(2)
        left.plotly_chart(px.line(x=fpr,y=tpr,labels={"x":"False positive rate","y":"True positive rate"},title="Test ROC curve"),use_container_width=True)
        right.plotly_chart(px.line(x=recall,y=precision,labels={"x":"Recall","y":"Precision"},title="Test precision-recall curve"),use_container_width=True)
        st.dataframe(trained["leaderboard"],hide_index=True)
        download(trained["leaderboard"],"model_comparison.csv")
        st.download_button("Download test metrics",pd.DataFrame([trained["metrics"]]).to_csv(index=False),"test_metrics.csv","text/csv")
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
    risk_filter=st.multiselect("Filter risk",["High","Medium","Low"],default=["High","Medium","Low"])
    search=st.text_input("Search customer ID")
    scored=scored.loc[scored.RiskCategory.isin(risk_filter)&scored.customerID.astype(str).str.contains(search,case=False,regex=False)].sort_values("ChurnProbability",ascending=False)
    st.dataframe(scored[["customerID","ChurnProbability","RiskCategory","RetentionAction"]],hide_index=True,column_config={"ChurnProbability":st.column_config.ProgressColumn("Churn probability",min_value=0,max_value=1,format="%.2f")})
    download(scored,"churn_predictions.csv")
elif page=="Individual Prediction":
    require_model()
    hero("Individual risk assessment","Enter a new customer profile for a personalized risk score.")
    try:
        entered=manual_customer(df)
        if entered is not None:
            st.session_state["manual_result"]=entered
        if "manual_result" in st.session_state:
            entered=st.session_state["manual_result"]
            result=score(entered)
            prediction_card(result.iloc[0])
            download(result,"individual_prediction.csv")
            if st.button("Explain this prediction"):
                factors=local_shap(trained,entered).head(15)
                st.plotly_chart(px.bar(factors,x="Contribution",y="Feature",orientation="h",color="Contribution"),use_container_width=True)
    except Exception as e:
        st.error(str(e))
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
    limit=st.number_input("Maximum campaign contacts",min_value=1,value=max(1,len(scored)),step=1)
    scored=scored.head(int(limit)).copy()
    scored["PriorityRank"]=range(1,len(scored)+1)
    scored["SuggestedChannel"]=scored.RiskCategory.map({"High":"Personal phone call","Medium":"Email or SMS","Low":"Routine engagement"})
    cols=["PriorityRank"]+cols+["SuggestedChannel"]
    a,b,c=st.columns(3)
    a.metric("Campaign candidates",len(scored))
    b.metric("High-risk contacts",int(scored.RiskCategory.eq("High").sum()))
    c.metric("Monthly billing exposure",f"${scored.MonthlyCharges.sum():,.2f}")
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
    query=st.text_input("Search customer records")
    view=df.loc[df.customerID.astype(str).str.contains(query,case=False,regex=False)]
    st.metric("Matching records",len(view))
    st.dataframe(view,hide_index=True)
    st.subheader("Missing values")
    st.dataframe(df.isna().sum().rename("Missing").reset_index())
    download(df,"cleaned_customers.csv")
