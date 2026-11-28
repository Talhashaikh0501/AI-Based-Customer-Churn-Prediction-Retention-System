import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance
from .data import make_features

def global_importance(trained):
    x,y=trained["test_X"],trained["test_y"]
    result=permutation_importance(trained["model"],x,y,scoring="roc_auc",n_repeats=3,random_state=42)
    return pd.DataFrame({"Feature":x.columns,"Importance":result.importances_mean}).sort_values("Importance",ascending=False)

def local_shap(trained,row):
    import shap
    model=trained["model"]
    x=make_features(row)
    background=trained["background"]
    names=list(x.columns)
    def predict(values):
        return model.predict_proba(pd.DataFrame(values,columns=names))[:,1]
    # Explain encoded numeric representation to support mixed categorical inputs.
    prep=model.named_steps["prep"]
    estimator=model.named_steps["classifier"]
    base=prep.transform(background)
    target=prep.transform(x)
    explainer=shap.Explainer(lambda v: estimator.predict_proba(v)[:,1],base,algorithm="permutation",seed=42)
    values=explainer(target,max_evals=2*target.shape[1]+1).values[0]
    return pd.DataFrame({"Feature":prep.get_feature_names_out(),"Contribution":values}).sort_values("Contribution",key=abs,ascending=False)
