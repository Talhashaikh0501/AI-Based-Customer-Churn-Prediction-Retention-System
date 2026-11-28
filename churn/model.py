import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from .data import REQUIRED, NUMERIC, make_features

def pipeline(model):
    numeric = NUMERIC + ["AvgChargesPerMonth","HasFiber","IsMonthToMonth","SupportServices"]
    categorical = [c for c in REQUIRED if c not in NUMERIC]
    prep = ColumnTransformer([
        ("num",Pipeline([("impute",SimpleImputer(strategy="median",keep_empty_features=True)),("scale",StandardScaler())]),numeric),
        ("cat",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="Unknown")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),categorical)
    ])
    return Pipeline([("prep",prep),("classifier",model)])

def metrics(y,p):
    pred = p>=.5
    return {"Accuracy":accuracy_score(y,pred),"Precision":precision_score(y,pred,zero_division=0),"Recall":recall_score(y,pred,zero_division=0),"F1":f1_score(y,pred,zero_division=0),"ROC AUC":roc_auc_score(y,p)}

def train_models(df):
    if "Churn" not in df or len(df)<50 or df.Churn.nunique()!=2 or df.Churn.value_counts().min()<10:
        raise ValueError("Training requires 50+ labeled rows and at least 10 per class.")
    X,y = make_features(df),df.Churn
    xd,xt,yd,yt = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    xa,xv,ya,yv = train_test_split(xd,yd,test_size=.25,stratify=yd,random_state=42)
    models = {"Logistic Regression":LogisticRegression(max_iter=1500),"Random Forest":RandomForestClassifier(n_estimators=150,min_samples_leaf=3,random_state=42,n_jobs=-1),"Gradient Boosting":GradientBoostingClassifier(random_state=42)}
    rows=[]
    for name,est in models.items():
        m=pipeline(est).fit(xa,ya)
        rows.append({"Model":name,**metrics(yv,m.predict_proba(xv)[:,1])})
    leaderboard=pd.DataFrame(rows).sort_values(["F1","ROC AUC"],ascending=False)
    name=leaderboard.iloc[0].Model
    model=pipeline(models[name]).fit(xd,yd)
    p=model.predict_proba(xt)[:,1]
    return {"model":model,"name":name,"leaderboard":leaderboard,"metrics":metrics(yt,p),"confusion":confusion_matrix(yt,p>=.5,labels=[0,1]),"background":xd.sample(min(50,len(xd)),random_state=42),"test_X":xt,"test_y":yt}

def predict_customers(model,df):
    out=df.copy()
    p=model.predict_proba(make_features(df))[:,1]
    out["ChurnProbability"]=p
    out["RiskCategory"]=np.select([p>=.7,p>=.3],["High","Medium"],default="Low")
    return out
