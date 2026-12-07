import argparse, json
from data_utils import load_ulb, inspect
p=argparse.ArgumentParser(); p.add_argument("--dataset",choices=["ulb"],default="ulb"); a=p.parse_args()
df=load_ulb()
print(json.dumps(inspect(df,"Class"),indent=2))
print("Time range:",float(df.Time.min()),"to",float(df.Time.max()))
print("Fraud by time-hour:")
print(df.assign(hour=(df.Time//3600)%24).groupby("hour").Class.agg(["count","sum"]).to_string())
