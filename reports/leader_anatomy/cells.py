import numpy as np, pandas as pd
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
tr = pd.read_pickle("train_annot.pkl"); te = pd.read_pickle("test_table.pkl"); te["day"] = te.frame_id.str.extract(r"_(2026\d{4})_")[0]
for df in (tr, te):
    df["cx"] = (df.x1 + df.x2) / 2; df["VL"] = np.maximum(df.veto, df.L); df["zone"] = np.where(df.cx < 330, "окно", "зал")
    df["vb"] = pd.cut(df.votes, [-1, 0, 2, 5, 6], labels=["0", "1-2", "3-5", "6"]).astype(str)
    df["grp"] = np.where(df.class_name == "person", "person-" + df.zone + "-P" + df.P.astype(int).astype(str), df.class_name)
t = tr[tr.VL == 0]
for d, g in t.groupby("day"):
    print("TRAIN без вето", d, "боксов/ошибок"); print(pd.crosstab(g.grp, g.vb).astype(str) + "/" + pd.crosstab(g.grp, g.vb, values=g.error, aggfunc="sum").fillna(0).astype(int).astype(str))
print("оба дня"); print(pd.crosstab(t.grp, t.vb).astype(str) + "/" + pd.crosstab(t.grp, t.vb, values=t.error, aggfunc="sum").fillna(0).astype(int).astype(str))
g = te[te.VL == 0]; print("TEST без вето: боксов"); print(pd.crosstab(g.grp, g.vb))
print("TEST вето:", te[te.VL == 1].grp.value_counts().to_dict()); print("TRAIN вето:", tr[tr.VL == 1].groupby("grp").error.agg(["size", "sum"]).to_dict("index"))
