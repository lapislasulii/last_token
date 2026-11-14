import numpy as np, pandas as pd
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
tr = pd.read_pickle("train_annot.pkl"); te = pd.read_pickle("test_table.pkl")
te["day"] = te.frame_id.str.extract(r"_(2026\d{4})_")[0]
for df in (tr, te):
    df["cx"] = (df.x1 + df.x2) / 2; df["VL"] = np.maximum(df.veto, df.L); df["zone"] = np.where(df.cx < 330, "окно", "зал")
    df["vtype"] = np.where(df.veto == 1, "V", np.where(df.L == 1, "L", "-"))
print("TRAIN: вето × число возражающих YOLO (боксов/ошибок)")
print(tr[tr.VL == 1].groupby(["class_name", "vtype", "votes"]).error.agg(["size", "sum"]).T)
print("TEST: вето × число возражающих YOLO (боксов)")
print(te[te.VL == 1].groupby(["class_name", "vtype", "votes"]).size().to_frame("n").T)
print("TEST вето и votes<=1:"); print(te[(te.VL == 1) & (te.votes <= 1)][["id", "frame_id", "class_name", "confidence", "votes", "P", "veto", "L", "zone", "score", "x1", "y1", "x2", "y2"]].to_string())
te["rank"] = te.score.rank(ascending=False, method="first").astype(int)
print("ранги таких боксов:", sorted(te[(te.VL == 1) & (te.votes <= 1)]["rank"].tolist()), "всего вето-слой:", int((te.VL == 1).sum()))
# люди: P и D
for name, df in (("train", tr), ("test", te)):
    p = df[(df.class_name == "person") & (df.VL == 0)]
    agg = {"n": ("P", "size")}
    if "error" in df: agg["err"] = ("error", "sum")
    print(name); print(p.assign(Dbin=pd.cut(p.votes, [-1, 0, 2, 5, 6], labels=["0", "1-2", "3-5", "6"])).groupby(["zone", "P", "Dbin"], observed=True).agg(**agg).T)
