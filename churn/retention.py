import pandas as pd

def recommend(row):
    rules=[
        (row.get("Contract")=="Month-to-month","Flexible contract","Offer a discounted annual plan"),
        (pd.notna(row.get("tenure")) and row["tenure"]<12,"New customer","Schedule onboarding and satisfaction check"),
        (row.get("TechSupport")=="No" and row.get("InternetService")!="No","No technical support","Offer a support consultation"),
        (row.get("PaymentMethod")=="Electronic check","Electronic check","Offer automatic payment incentives"),
        (pd.notna(row.get("MonthlyCharges")) and row["MonthlyCharges"]>=80,"High monthly charges","Review cheaper bundles")
    ]
    selected=[(reason,action) for match,reason,action in rules if match]
    return ("; ".join(r for r,a in selected),"; ".join(a for r,a in selected)) if selected else ("No rule triggered","Monitor satisfaction")

def enrich_predictions(df):
    out=df.copy()
    pairs=out.apply(recommend,axis=1)
    out["RetentionFactors"]=pairs.map(lambda p:p[0])
    out["RetentionAction"]=pairs.map(lambda p:p[1])
    return out
