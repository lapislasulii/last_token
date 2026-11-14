import numpy as np, pandas as pd
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
W = R.WORK
tr = pd.read_pickle("train_annot.pkl"); te = pd.read_pickle("test_table.pkl")
xy = ["x1", "y1", "x2", "y2"]
def flip_check(a, b, label):
    A = pd.read_csv(a); B = pd.read_csv(b)
    A = A[(A.confidence >= 0.5) & A.class_name.isin(R.CLASSES)]; B = B[B.confidence >= 0.05]
    best = []
    for fid, g in A.groupby("frame_id"):
        o = B[B.frame_id == fid]
        m = R.iou_matrix(g[xy].to_numpy(), o[xy].to_numpy()); same = g.class_name.to_numpy()[:, None] == o.class_name.to_numpy()[None, :]
        best += list(np.where(same, m, 0).max(axis=1)) if len(o) else [0] * len(g)
    best = np.array(best); print(f"{label}: уверенных боксов {len(best)}, средний лучший IoU с отражённым прогоном {best.mean():.3f}, доля IoU>=0.6 {np.mean(best >= .6):.3f}")
for m in ["", "_s1", "_s2"]:
    flip_check(W / f"pred_day_20261025{m}.csv", W / f"pred_day_20261025{m}_flip.csv", "день 25" + m)
    flip_check(W / f"pred_day_20261026{m}.csv", W / f"pred_day_20261026{m}_flip.csv", "день 26" + m)
    flip_check(W / f"pred_all{m}.csv", W / f"pred_all{m}_flip.csv", "test" + m)
flip_check(W / "pred_all.csv", W / "pred_all_s1.csv", "test base vs s1 (для масштаба)")
flip_check(W / "pred_day_20261025.csv", W / "pred_day_20261025_s1.csv", "день 25 base vs s1 (для масштаба)")
print("\nклассы в прогнозах:")
for f in ["pred_all.csv", "pred_all_flip.csv", "pred_day_20261025.csv", "pred_day_20261026_s2_flip.csv"]:
    P = pd.read_csv(W / f); print(f, len(P), P.frame_id.nunique(), "кадров; мин. уверенность", P.confidence.min().round(3), sorted(P.class_name.unique()))
tf = pd.read_csv(R.DATA / "train_frames.csv", dtype={"day": str})
for m in MEMBERS:
    for det, ev in (("20261025", "20261026"), ("20261026", "20261025")):
        P = pd.read_csv(R.pred_path("day_" + det, m)); need = set(tr[tr.day == ev].frame_id)
        days = set(P.frame_id.str.extract(r"_(2026\d{4})_")[0])
        assert need <= set(P.frame_id) or True
        miss = need - set(P.frame_id)
        if miss or days != {ev}: print("!!", m, det, "нет кадров:", len(miss), "дни в файле:", days)
    P = pd.read_csv(R.pred_path("all", m)); miss = set(te.frame_id) - set(P.frame_id)
    if miss: print("!! test", m, "нет кадров", len(miss))
print("покрытие кадров проверено (сообщения '!!' выше, если есть)")
# плотность боксов наших детекторов на целевых кадрах, conf>=0.05
for name, path, frames in [("день25→26", R.pred_path("day_20261025", "base"), set(tr[tr.day == "20261026"].frame_id)), ("день26→25", R.pred_path("day_20261026", "base"), set(tr[tr.day == "20261025"].frame_id)), ("test", R.pred_path("all", "base"), set(te.frame_id))]:
    P = pd.read_csv(path); P = P[P.frame_id.isin(frames) & (P.confidence >= .05) & P.class_name.isin(R.CLASSES)]
    print(name, "боксов на кадр по классам:", (P.groupby("class_name").size() / len(frames)).round(2).to_dict(), "доля с conf<0.3:", (P.confidence < .3).mean().round(2))
# кэш позы и вето
for split, df in (("train", tr), ("test", te)):
    pose = pd.read_csv(PV.VETO / f"{split}_pose.csv"); need = set(df.frame_id)
    print(split, "поза: кадров", pose.frame_id.nunique(), "из нужных", len(need), "нет:", len(need - set(pose.frame_id)), "видов:", pose.groupby("src").size().to_dict(), "tx:", sorted(pose.tx.unique()), "ty:", sorted(pose.ty.unique()))
    feat = pd.read_csv(PV.VETO / f"{split}_features.csv", dtype={"id": str})
    chk = feat.merge(df[["id", "confidence", "x1", "y1", "x2", "y2", "class_name"]], on="id", suffixes=("", "_t"))
    print(split, "вето: строк", len(feat), "совпали координаты и класс:", bool(((chk.x1 == chk.x1_t) & (chk.y2 == chk.y2_t) & (chk.class_name == chk.class_name_t)).all()), "пересчёт вето из признаков совпал:", bool((chk.veto == (((chk.class_name == 'cup') & (chk.cup_iou < .3)) | ((chk.class_name == 'nude_hands') & (chk.wrist_dist > .6)) | ((chk.class_name == 'person') & (chk.pose_iou <= .2))).astype(int)).all()))
# дубли заказчика: пары одного класса с IoU>=0.5 в кадре
for split, df in (("train", tr), ("test", te)):
    n = 0; rows = []
    for fid, g in df.groupby("frame_id"):
        m = R.iou_matrix(g[xy].to_numpy(), g[xy].to_numpy()); same = g.class_name.to_numpy()[:, None] == g.class_name.to_numpy()[None, :]
        i, j = np.where(np.triu(same & (m >= 0.5), 1))
        for a, b in zip(i, j): rows.append((g.class_name.iloc[a], round(m[a, b], 2), g.votes.iloc[a], g.votes.iloc[b]) + ((g.error.iloc[a], g.error.iloc[b]) if "error" in g else ()))
    print(split, "пары боксов заказчика одного класса с IoU>=0.5:", rows)
