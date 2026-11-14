"""Тип каждой ошибки по ручным боксам train: геометрия / дубль / чужой класс / ложное срабатывание."""
import numpy as np, pandas as pd
from common import *

def human_boxes():
    h = R.load("human_boxes_train.csv")
    h["x1"] = (h.cx - h.w / 2) * 1280; h["x2"] = (h.cx + h.w / 2) * 1280
    h["y1"] = (h.cy - h.h / 2) * 720; h["y2"] = (h.cy + h.h / 2) * 720
    return h

def annotate(df):
    h = human_boxes(); xy = ["x1", "y1", "x2", "y2"]
    out = []
    for fid, g in df.groupby("frame_id"):
        hh = h[h.frame_id == fid]
        m = R.iou_matrix(g[xy].to_numpy(), hh[xy].to_numpy())
        same = g.class_name.to_numpy()[:, None] == hh.class_name.to_numpy()[None, :]
        matched = R.one_to_one(m, same)
        for i, r in enumerate(g.itertuples()):
            ms = np.where(same[i], m[i], 0) if len(hh) else np.zeros(1)
            mo = np.where(~same[i], m[i], 0) if len(hh) else np.zeros(1)
            j = int(ms.argmax()); jo = int(mo.argmax())
            hb = hh.iloc[j] if len(hh) and ms[j] > 0 else None
            out.append(dict(id=r.id, relabel=int(not matched[i]), h_iou=float(ms.max()), h_iou_other=float(mo.max()),
                            h_other_class=hh.class_name.iloc[jo] if len(hh) and mo[jo] > 0 else "",
                            hx1=hb.x1 if hb is not None else np.nan, hy1=hb.y1 if hb is not None else np.nan,
                            hx2=hb.x2 if hb is not None else np.nan, hy2=hb.y2 if hb is not None else np.nan))
    a = pd.DataFrame(out)
    df = df.merge(a, on="id")
    def kind(r):
        if not r.error: return "ok"
        if r.h_iou >= 0.6: return "дубль"
        if r.h_iou_other >= 0.6: return "чужой класс:" + r.h_other_class
        if r.h_iou >= 0.3: return "геометрия"
        if r.h_iou >= 0.1: return "геометрия грубая"
        if r.h_iou_other >= 0.3: return "чужой класс~:" + r.h_other_class
        return "ложное"
    df["kind"] = [kind(r) for r in df.itertuples()]
    return df

if __name__ == "__main__":
    tr = pd.read_pickle("train_table.pkl")
    # нужна разметка на кадре со всеми боксами, включая столы, но сопоставление по классам независимое
    a = annotate(tr)
    print("метка воспроизведена:", (a.relabel == a.error).mean(), (a.relabel != a.error).sum())
    print(a[a.relabel != a.error][["id", "frame_id", "class_name", "error", "relabel", "h_iou"]])
    print(pd.crosstab([a.day, a.class_name], a.kind))
    a.to_pickle("train_annot.pkl")
    h = human_boxes(); print(h.class_name.value_counts().to_dict()); print(h.source.value_counts().to_dict(), h.evaluated_class.value_counts().to_dict())
