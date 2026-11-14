import numpy as np, pandas as pd
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
tr = pd.read_pickle("train_annot.pkl"); te = pd.read_pickle("test_table.pkl")
te["day"] = te.frame_id.str.extract(r"_(2026\d{4})_")[0]
for df in (tr, te):
    df["cx"] = (df.x1 + df.x2) / 2; df["VL"] = np.maximum(df.veto, df.L)
    df["layer"] = np.where(df.VL == 1, "вето", np.where(df.D == 0, "D=0", "0<D"))
print("== состав классов по дням (доля)")
print(pd.concat([tr.groupby("day").class_name.value_counts(normalize=True).unstack(), te.groupby("day").class_name.value_counts(normalize=True).unstack()]).round(3))
print(pd.concat([tr.groupby("day").size(), te.groupby("day").size()]), tr.groupby("day").frame_id.nunique(), te.groupby("day").frame_id.nunique())
print("== средний D, P, вето, L по классам и дням")
f = lambda df: df.groupby(["day", "class_name"]).agg(n=("D", "size"), D=("D", "mean"), D0=("D", lambda x: (x == 0).mean()), D1=("D", lambda x: (x == 1).mean()), P=("P", "mean"), veto=("veto", "mean"), L=("L", "mean"), conf=("confidence", "mean"), err=("error", "mean") if "error" in df else ("D", "size"))
print(pd.concat([f(tr), f(te)]).round(3))
print("== слои")
print(pd.concat([tr.groupby("day").layer.value_counts(normalize=True).unstack(), te.groupby("day").layer.value_counts(normalize=True).unstack()]).round(3))
print("== окно: доля людей у окна"); 
for df in (tr, te): print(df[df.class_name == "person"].groupby("day").apply(lambda g: pd.Series({"n": len(g), "окно": (g.cx < 330).mean(), "D_окно": g.D[g.cx < 330].mean(), "D_зал": g.D[g.cx >= 330].mean()})).round(3))
# согласие между участниками: доля боксов, где голоса не единогласны
for name, df in (("train", tr), ("test", te)):
    print(name, "единогласно 0:", (df.votes == 0).mean().round(3), "единогласно 6:", (df.votes == 6).mean().round(3), "раскол:", ((df.votes > 0) & (df.votes < 6)).mean().round(3))
# средний iou_same по участникам
for name, df in (("train", tr), ("test", te)):
    print(name, df.groupby("class_name")[[f"iou_{m}" for m in MEMBERS]].mean().mean(axis=1).round(3).to_dict(), {c: round(float((g[[f"iou_{m}" for m in MEMBERS]].mean(axis=1) .between(0.5, 0.7)).mean()), 3) for c, g in df.groupby("class_name")})
