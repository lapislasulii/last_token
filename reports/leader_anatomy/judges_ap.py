import numpy as np, pandas as pd
from common import *
from labels import human_boxes
h = human_boxes(); h["day"] = h.frame_id.str.extract(r"_(2026\d{4})_")[0]; xy = ["x1", "y1", "x2", "y2"]
other = {"20261025": "20261026", "20261026": "20261025"}
def det_ap(P, H, thr=0.6):
    """AP детектора по ручным боксам: жадное сопоставление по убыванию уверенности, IoU >= thr."""
    P = P.sort_values("confidence", ascending=False); used = {f: np.zeros(len(g), bool) for f, g in H.groupby("frame_id")}
    HB = {f: g[xy].to_numpy() for f, g in H.groupby("frame_id")}; tp = []
    for r in P.itertuples():
        hb = HB.get(r.frame_id)
        if hb is None: tp.append(0); continue
        iou = R.iou_matrix(np.array([[r.x1, r.y1, r.x2, r.y2]]), hb)[0]; iou[used[r.frame_id]] = 0
        j = iou.argmax()
        if iou[j] >= thr: used[r.frame_id][j] = True; tp.append(1)
        else: tp.append(0)
    tp = np.array(tp); 
    if not len(tp) or not len(H): return 0.0
    ctp = np.cumsum(tp); prec = ctp / (np.arange(len(tp)) + 1); rec = ctp / len(H)
    return float(np.sum(prec * tp) / len(H))
rows = []
frames_day = {d: set(pd.read_csv(R.DATA / "train_context.csv").frame_id[lambda s: s.str.contains("_" + d + "_")]) for d in R.DAYS}
for m in ["base", "s1", "s2", "base_flip", "s1_flip", "s2_flip", "rfdetr704", "rfdetr1120", "rfdetr1120_flip"]:
    for d in R.DAYS:
        P = pd.read_csv(R.pred_path("day_" + other[d], m)); P = P[P.frame_id.isin(frames_day[d])]
        row = dict(judge=m, day=d, boxes_per_frame_005=round((P[P.class_name.isin(R.CLASSES)].confidence >= .05).sum() / len(frames_day[d]), 1), boxes_per_frame_03=round((P[P.class_name.isin(R.CLASSES)].confidence >= .3).sum() / len(frames_day[d]), 1))
        for c in R.CLASSES:
            row[c] = round(det_ap(P[P.class_name == c], h[(h.day == d) & (h.class_name == c)]), 3)
        rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print("ручных боксов на кадр:", (h[h.class_name.isin(R.CLASSES)].groupby("day").size() / 42).round(1).to_dict())
te_frames = set(pd.read_csv(R.DATA / "test.csv").frame_id)
for m in ["base", "s1", "rfdetr704", "rfdetr1120"]:
    P = pd.read_csv(R.pred_path("all", m)); P = P[P.frame_id.isin(te_frames) & P.class_name.isin(R.CLASSES)]
    print("test", m, "боксов на кадр conf>=0.05:", round((P.confidence >= .05).sum() / len(te_frames), 1), "conf>=0.3:", round((P.confidence >= .3).sum() / len(te_frames), 1), "conf>=0.5:", round((P.confidence >= .5).sum() / len(te_frames), 1))
for m in ["base", "rfdetr704", "rfdetr1120"]:
    for d in R.DAYS:
        P = pd.read_csv(R.pred_path("day_" + other[d], m)); fr = set(R.load("train.csv").query("class_name != 'table'").frame_id) & frames_day[d]; P = P[P.frame_id.isin(fr) & P.class_name.isin(R.CLASSES)]
        print("train", d, m, "боксов на кадр (кадры с боксами заказчика) conf>=0.05:", round((P.confidence >= .05).sum() / len(fr), 1), "conf>=0.3:", round((P.confidence >= .3).sum() / len(fr), 1), "conf>=0.5:", round((P.confidence >= .5).sum() / len(fr), 1))
