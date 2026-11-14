import numpy as np, pandas as pd
from common import *
xy = ["x1", "y1", "x2", "y2"]
tr = pd.read_pickle("train_annot.pkl"); te = pd.read_pickle("test_table.pkl")
def agree(A, B, frames, ta=0.5, tb=0.25):
    out = {}
    for c in R.CLASSES:
        a = A[(A.class_name == c) & (A.confidence >= ta) & A.frame_id.isin(frames)]; b = B[(B.class_name == c) & (B.confidence >= tb)]
        hit = tot = 0
        for fid, g in a.groupby("frame_id"):
            o = b[b.frame_id == fid]; m = R.iou_matrix(g[xy].to_numpy(), o[xy].to_numpy()); hit += R.one_to_one(m, np.ones_like(m, dtype=bool)).sum(); tot += len(g)
        out[c] = f"{hit}/{tot}={hit/max(tot,1):.2f}"
    return out
other = {"20261025": "20261026", "20261026": "20261025"}
print("Доля уверенных (>=0.5) боксов судьи A, у которых есть пара (IoU>=0.6) среди боксов судьи B (>=0.25)")
for a, b in [("rfdetr1120", "base"), ("base", "rfdetr1120"), ("base", "s1"), ("rfdetr1120", "rfdetr704")]:
    for d in R.DAYS:
        fr = set(tr[tr.day == d].frame_id)
        print(f"train {d} {a}->{b}:", agree(pd.read_csv(R.pred_path('day_' + other[d], a)), pd.read_csv(R.pred_path('day_' + other[d], b)), fr))
    print(f"test           {a}->{b}:", agree(pd.read_csv(R.pred_path('all', a)), pd.read_csv(R.pred_path('all', b)), set(te.frame_id)))
# согласие судей с боксами заказчика по классам: доля боксов заказчика без пары
print("\nДоля боксов заказчика без пары у судьи (порог уверенности судьи 0.05 / 0.30)")
for m in ["base", "rfdetr1120", "rfdetr704"]:
    for thr in (0.05, 0.3):
        rows = {}
        for d in R.DAYS:
            g = tr[tr.day == d]; f = R.agreement_features(g, pd.read_csv(R.pred_path("day_" + other[d], m)), min_conf=thr).set_index("id").reindex(g.id)
            rows["train " + d] = (~f.matched.to_numpy()).astype(float); rows["cls " + d] = g.class_name.to_numpy(); rows["err " + d] = g.error.to_numpy()
        f = R.agreement_features(te, pd.read_csv(R.pred_path("all", m)), min_conf=thr).set_index("id").reindex(te.id)
        t = pd.Series((~f.matched.to_numpy()).astype(float)).groupby(te.class_name.to_numpy()).mean().round(2).to_dict()
        tt = {d: pd.Series(rows["train " + d]).groupby(rows["cls " + d]).mean().round(2).to_dict() for d in R.DAYS}
        prec = {d: {c: f"{int(rows['err ' + d][(rows['train ' + d] == 1) & (rows['cls ' + d] == c)].sum())}/{int(((rows['train ' + d] == 1) & (rows['cls ' + d] == c)).sum())}" for c in R.CLASSES} for d in R.DAYS}
        rec = {d: {c: f"{int(rows['err ' + d][(rows['train ' + d] == 1) & (rows['cls ' + d] == c)].sum())}/{int(rows['err ' + d][rows['cls ' + d] == c].sum())}" for c in R.CLASSES} for d in R.DAYS}
        print(m, thr, "\n   train:", tt, "\n   test: ", t, "\n   точность возражений (ошибок/возражений):", prec, "\n   полнота (пойманных ошибок/ошибок):", rec)
