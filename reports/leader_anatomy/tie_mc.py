"""Насколько вероятно, что два разных файла получают одинаковый Public AP до 5 знаков.
Метки test неизвестны: разыгрываем их по долям ошибок в ячейках train (это модель, а не разметка)."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as APS
from variants import prep, tr, te
tv = pd.read_pickle("test_variants.pkl").set_index("id").reindex(te.id)
for c in ["flip", "leader", "pose_w050", "rf1120", "spec"]: te[c] = tv[c].to_numpy()
f = tr[tr.VL == 0]; n = f.groupby(["grp", "vb"]).error.size(); e = f.groupby(["grp", "vb"]).error.sum()
p = np.array([(e.get(k, 0) + 1) / (n.get(k, 0) + 2) for k in zip(te.grp, te.vb)]); p = np.where(te.VL == 1, 0.95, p)
rng = np.random.default_rng(0); frames = te.frame_id.unique(); fid = te.frame_id.to_numpy()
for shrink in (1.0, 0.45):
    odds = p / (1 - p) * shrink; q = odds / (1 + odds)
    res = {k: [] for k in ["leader-flip", "pose_w050-leader", "rf1120-leader", "spec-leader"]}; rate = []
    for _ in range(3000):
        y = rng.random(len(te)) < q
        pub = np.isin(fid, rng.choice(frames, len(frames) // 2, replace=False))
        if y[pub].sum() < 5: continue
        ap = {c: APS(y[pub], te[c].to_numpy()[pub]) for c in ["flip", "leader", "pose_w050", "rf1120", "spec"]}
        res["leader-flip"].append(ap["leader"] - ap["flip"]); res["pose_w050-leader"].append(ap["pose_w050"] - ap["leader"])
        res["rf1120-leader"].append(ap["rf1120"] - ap["leader"]); res["spec-leader"].append(ap["spec"] - ap["leader"]); rate.append(y[pub].mean())
    print(f"\nмодель меток: шансы ошибки × {shrink}; доля ошибок на Public в среднем {np.mean(rate):.2f}")
    for k, v in res.items():
        v = np.array(v); print(f"  {k:18s} среднее {v.mean():+.4f}, ст. откл. {v.std():.4f}, доля |Δ|<0.000005: {np.mean(np.abs(v) < 5e-6):.4f}, квантили 5/50/95%: {np.quantile(v, [.05, .5, .95]).round(4)}")
