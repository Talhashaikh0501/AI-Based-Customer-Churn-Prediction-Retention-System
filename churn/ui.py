import streamlit as st
import pandas as pd
import plotly.express as px
from .data import REQUIRED, NUMERIC, clean_customers

RISK_COLORS={"High":"#DC2626","Medium":"#D97706","Low":"#059669"}

def theme():
    st.markdown("""<style>
    .block-container{padding-top:2rem;max-width:1450px}
    [data-testid="stMetric"]{background:#ffffff;border:1px solid #dce5ed;border-radius:16px;padding:18px;box-shadow:0 3px 12px #142b4210}
    [data-testid="stSidebar"]{background:#e8f0f5}
    h1,h2,h3{letter-spacing:-.035em}
    .cg-hero{background:linear-gradient(120deg,#102b46,#116b70);color:white;padding:26px 30px;border-radius:20px;margin-bottom:22px}
    .cg-hero h2{color:white;margin:0;font-size:30px}.cg-hero p{color:#d1e9ee;margin:8px 0 0}
    </style>""",unsafe_allow_html=True)

def hero(title,subtitle):
    # Call only with application-owned static strings.
    st.markdown(f'<div class="cg-hero"><h2>{title}</h2><p>{subtitle}</p></div>',unsafe_allow_html=True)

def manual_customer(df):
    options={"gender":["Female","Male"],"Partner":["Yes","No"],"Dependents":["Yes","No"],"PhoneService":["Yes","No"],"MultipleLines":["Yes","No","No phone service"],"InternetService":["DSL","Fiber optic","No"],"Contract":["Month-to-month","One year","Two year"],"PaperlessBilling":["Yes","No"],"PaymentMethod":["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]}
    for c in ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]:
        options[c]=["Yes","No","No internet service"]
    with st.form("manual_customer"):
        row={"customerID":st.text_input("Customer ID","NEW-CUSTOMER")}
        cols=st.columns(3)
        for i,c in enumerate(REQUIRED):
            with cols[i%3]:
                if c=="SeniorCitizen":
                    row[c]=st.selectbox("Senior citizen",[0,1],format_func=lambda v:"Yes" if v else "No")
                elif c in NUMERIC:
                    default=float(df[c].median()) if df[c].notna().any() else 0.0
                    row[c]=st.number_input(c,min_value=0.0,value=default,step=1.0 if c=="tenure" else .01)
                else:
                    row[c]=st.selectbox(c,options[c])
        submitted=st.form_submit_button("Predict churn",type="primary")
    if submitted:
        if row["PhoneService"]=="No":
            row["MultipleLines"]="No phone service"
        elif row["MultipleLines"]=="No phone service":
            row["MultipleLines"]="No"
        for c in ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]:
            if row["InternetService"]=="No":
                row[c]="No internet service"
            elif row[c]=="No internet service":
                row[c]="No"
        return clean_customers(pd.DataFrame([row]))
    return None

def risk_chart(scored):
    counts=scored.RiskCategory.value_counts().rename_axis("Risk").reset_index(name="Customers")
    return px.pie(counts,names="Risk",values="Customers",hole=.65,color="Risk",color_discrete_map=RISK_COLORS,title="Customer risk distribution")

def prediction_card(row):
    a,b,c=st.columns(3)
    a.metric("Churn probability",f"{row.ChurnProbability:.1%}")
    b.metric("Risk category",row.RiskCategory)
    c.metric("Monthly charges",f"${row.MonthlyCharges:,.2f}")
    st.progress(float(row.ChurnProbability))
    st.write("**Business rule triggers:**",row.RetentionFactors)
    st.info(row.RetentionAction)
