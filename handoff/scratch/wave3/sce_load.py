import pandas as pd, numpy as np, time
keep = ["date","userid","tenure","weight","Q8v2part2","Q9_mean","Q9c_mean","Q9bv2part2","survey_date"]
frames = []
for f in ("frbny-sce-public-microdata-complete-13-16.xlsx","frbny-sce-public-microdata-complete-17-19.xlsx","frbny-sce-public-microdata-20-24.xlsx","frbny-sce-public-microdata-latest.xlsx"):
    t = time.time()
    x = pd.read_excel("/tmp/sce/"+f, engine="calamine", header=1)
    print(f, x.shape, "%.0fs"%(time.time()-t), [c for c in keep if c not in x.columns], x.date.min(), x.date.max(), flush=True)
    frames.append(x[[c for c in keep if c in x.columns]])
d = pd.concat(frames, ignore_index=True)
for c in d.columns:
    if c != "survey_date": d[c] = pd.to_numeric(d[c], errors="coerce")
d.to_parquet("/tmp/sce/sce_micro.parquet") if False else d.to_csv("/tmp/sce/sce_micro.csv", index=False)
print(d.shape, d.date.min(), d.date.max()); print(d.groupby("date").userid.count().describe())
