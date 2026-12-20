import pandas as pd

tr = pd.read_csv("data/train_test.csv", parse_dates=["date"])
va = pd.read_csv("data/validation.csv", parse_dates=["date"])

print(tr.shape, va.shape)
print(tr.head())
print(tr.isna().sum())
print(tr.describe().T)

print("Train dates:", tr["date"].min(), "to", tr["date"].max())
print("Val dates:  ", va["date"].min(), "to", va["date"].max())

print("Negative weights:", (tr["weight"] < 0).sum())
print("Duplicate load_ids:", tr["load_id"].duplicated().sum())

new_cities = set(va["pickup"]) | set(va["delivery"])
new_cities -= set(tr["pickup"]) | set(tr["delivery"])
print("Cities only in validation:", new_cities)

print(tr.groupby("equipment")["posted_rate"].describe())
print("Rate per mile:", (tr["posted_rate"] / tr["distance"]).describe())