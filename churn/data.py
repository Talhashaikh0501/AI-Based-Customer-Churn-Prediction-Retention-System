import pandas as pd
TARGET = "Churn"
ID = "customerID"
NUMERIC = ["tenure","MonthlyCharges","TotalCharges","SeniorCitizen"]
REQUIRED = ["gender","SeniorCitizen","Partner","Dependents","tenure","PhoneService","MultipleLines","InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies","Contract","PaperlessBilling","PaymentMethod","MonthlyCharges","TotalCharges"]

def clean_customers(frame):
    df = frame.copy()
    df.columns = df.columns.str.strip()
    if df.empty or df.columns.duplicated().any():
        raise ValueError("Empty data or duplicate columns")
    missing = set(REQUIRED)-set(df.columns)
    if missing:
        raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    if ID not in df:
        df[ID] = [f"CUSTOMER-{i+1:05d}" for i in range(len(df))]
    if df[ID].isna().any() or df[ID].duplicated().any():
        raise ValueError("Customer IDs must be unique and nonempty")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c],errors="coerce")
        if df[c].dropna().lt(0).any():
            raise ValueError(f"Negative values in {c}")
    for c in set(REQUIRED)-set(NUMERIC):
        df[c] = df[c].map(lambda x: str(x).strip() if pd.notna(x) and str(x).strip() else float("nan"))
    if TARGET in df:
        y = df[TARGET].astype(str).str.strip().str.lower().map({"yes":1,"no":0,"1":1,"0":0})
        if y.isna().any():
            raise ValueError("Churn must be Yes/No or 1/0")
        df[TARGET] = y.astype(int)
    return df

def read_customers(source):
    return clean_customers(pd.read_csv(source))

def make_features(df):
    x = df[REQUIRED].copy()
    x["AvgChargesPerMonth"] = x.TotalCharges / x.tenure.replace(0,float("nan"))
    x["HasFiber"] = x.InternetService.eq("Fiber optic").astype(int)
    x["IsMonthToMonth"] = x.Contract.eq("Month-to-month").astype(int)
    x["SupportServices"] = x[["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport"]].eq("Yes").sum(axis=1)
    return x
