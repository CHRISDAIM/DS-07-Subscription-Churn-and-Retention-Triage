"""Rank 30-day inactivity risk, never infer cancellation or treatment effect."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from common import save,top_indices
from retail import ingest,splits,FEATURES

def evaluate(y,score,prob=None):
    out={"average_precision":average_precision_score(y,score),"roc_auc":roc_auc_score(y,score),"capacity":[]}
    if prob is not None: out["brier"]=brier_score_loss(y,prob)
    for frac in [.05,.1,.2,.3,.5]:
        ix=top_indices(score,frac)
        hits=int(y[ix].sum())
        out["capacity"].append({"fraction":frac,"contacts":len(ix),"flagged_inactive":hits,"precision":hits/len(ix),"recall":hits/int(y.sum())})
    return out
def main():
    data,p=ingest()
    train,val,test=splits(data)
    y=test.inactive_30d.to_numpy()
    def features():
        return ColumnTransformer([("number",StandardScaler(),FEATURES[:-2]+["tenure"]),("country",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["country"])])
    candidates={"logistic":make_pipeline(features(),LogisticRegression(max_iter=500)),
                "histogram_boosting":make_pipeline(features(),HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=17))}
    scores={}
    for name,model in candidates.items():
        model.fit(train[FEATURES],train.inactive_30d)
        scores[name]=average_precision_score(val.inactive_30d,model.predict_proba(val[FEATURES])[:,1])
    winner=max(scores,key=scores.get)
    probs=candidates[winner].predict_proba(test[FEATURES])[:,1]
    base=np.full(len(y),train.inactive_30d.mean())
    groups=[]
    for cut in [0, .2,.4,.6,.8,1.000001]:
        if cut>1: break
        bound=cut+.2 if cut<.8 else 1.00001
        m=(probs>=cut)&(probs<bound)
        if m.any(): groups.append({"lower_bound":cut,"n":int(m.sum()),"observed":float(y[m].mean()),"mean_probability":float(probs[m].mean())})
        if cut==.8: break
    save({"source":p,"test_cohort":"2011-09-01; next 30 days","eligible":len(y),"inactivity_rate":y.mean(),"validation_ap":scores,"selected_model":winner,"methods":{"score":evaluate(y,probs,probs),"recency":evaluate(y,test.recency.to_numpy()),"historical_rate":evaluate(y,base,base)},"calibration":groups,"monitoring":["past-window missingness and new-country rate","weekly cohort inactivity recalibration once labels mature","lagged top-decile precision; hold campaign rollout until independent randomized lift test"]})
if __name__=="__main__": main()
