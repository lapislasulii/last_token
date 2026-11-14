import numpy as np, pandas as pd
from common import *
from labels import human_boxes
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
h = human_boxes(); h["day"] = h.frame_id.str.extract(r"_(2026\d{4})_")[0]; xy = ["x1", "y1", "x2", "y2"]
pose = pd.read_csv(PV.VETO / "train_pose.csv"); pose = pose[(pose.src == "full")].rename(columns={"conf": "confidence"}); pose["class_name"] = "person"
def quality(pred_for_day, label, classes=R.CLASSES, conf=0.05, frames=None):
    out = {}
    for c in classes:
        tot = hit = 0; ious = []; extra = 0
        for d in R.DAYS:
            P = pred_for_day(d); P = P[(P.class_name == c) & (P.confidence >= conf)]
            H = h[(h.day == d) & (h.class_name == c)]
            if frames is not None: H = H[H.frame_id.isin(frames)]
            for fid, g in H.groupby("frame_id"):
                o = P[P.frame_id == fid]; m = R.iou_matrix(g[xy].to_numpy(), o[xy].to_numpy())
                mt = R.one_to_one(m, np.ones_like(m, dtype=bool)); tot += len(g); hit += mt.sum()
                if len(o): ious += list(m.max(axis=1))
                else: ious += [0] * len(g)
        out[c] = f"{hit}/{tot}={hit/max(tot,1):.2f} (ср.IoU {np.mean(ious):.2f}, доля 0.5-0.7: {np.mean((np.array(ious)>=.5)&(np.array(ious)<.7)):.2f})"
    print(label, out)
other = {"20261025": "20261026", "20261026": "20261025"}
for m in ["base", "s1", "s2", "base_flip"]:
    quality(lambda d, m=m: pd.read_csv(R.pred_path("day_" + other[d], m)), f"YOLO {m}")
for m in ["rfdetr704", "rfdetr1120", "rfdetr1120_flip"]:
    quality(lambda d, m=m: pd.read_csv(R.pred_path("day_" + other[d], m)), f"RF {m} conf>=0.05")
    quality(lambda d, m=m: pd.read_csv(R.pred_path("day_" + other[d], m)), f"RF {m} conf>=0.30", conf=0.3)
fr = set(pose.frame_id)
quality(lambda d: pose, "поза (полный кадр, conf>=0.5), только кадры с боксами заказчика", classes=["person"], conf=0.5, frames=fr)
quality(lambda d: pd.read_csv(R.pred_path("day_" + other[d], "base")), "YOLO base на тех же кадрах", classes=["person"], frames=fr)
cust = R.load("train.csv"); cust = cust[cust.class_name != "table"]
quality(lambda d: cust, "детектор заказчика (для масштаба), кадры с его боксами", frames=set(cust.frame_id), conf=0)
