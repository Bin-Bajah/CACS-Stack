import streamlit as st
import pandas as pd
from pathlib import Path
st.set_page_config(page_title="CACS-Stack Fraud Detection", layout="wide")
st.title("CACS-Stack | Credit Card Fraud Detection")
st.caption("Competence-Aware Cost-Sensitive Stacking — research prototype")
st.warning("This interface is a prototype. It only scores transactions after a compatible trained model has been produced; it does not claim that missing experiments have been run.")
model_files = sorted(Path("models").glob("cacs_ulb_*.joblib"))
if not model_files:
    st.info("No trained model found. Install requirements, obtain the ULB dataset and run the training command in README.md.")
else:
    import joblib, numpy as np
    from src.models import raw_score, calibrated_probability, make_meta_features
    from src.metrics import alert_cost
    chosen=st.selectbox("Trained model",model_files,format_func=lambda x:x.name)
    model=joblib.load(chosen)
    up=st.file_uploader("Upload a CSV containing the ULB model features and Amount",type=["csv"])
    if up:
        df=pd.read_csv(up)
        needed=set(model["feature_columns"]+["Amount"])
        if not needed.issubset(df.columns):
            st.error(f"Missing columns: {sorted(needed-set(df.columns))}")
        else:
            X=df[model["feature_columns"]].replace([np.inf,-np.inf],np.nan)
            Xs=model["scaler"].transform(model["imputer"].transform(X))
            bp={}
            for name,m in model["base_models"].items():
                s=raw_score(m,Xs,name)
                bp[name]=calibrated_probability(model["base_calibrators"][name],s)
            M=make_meta_features(Xs,bp,model["pca"],model["neighbors"],model["yref"],model["pref"],df.Amount.to_numpy())
            s=np.clip(model["meta"].predict_proba(M)[:,1],1e-6,1-1e-6)
            p=calibrated_probability(model["meta_calibrator"],np.log(s/(1-s)))
            ca=st.number_input("Investigation cost (Ca)",min_value=.01,value=5.0)
            alert,_,_=alert_cost(np.zeros(len(p)),p,df.Amount.to_numpy(),ca)
            out=df.copy(); out["fraud_probability"]=p; out["alert"]=(p*out.Amount>ca).astype(int)
            st.dataframe(out.head(100),use_container_width=True)
            st.download_button("Download scored CSV",out.to_csv(index=False),"cacs_scored_transactions.csv","text/csv")
