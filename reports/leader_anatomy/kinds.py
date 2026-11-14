import numpy as np, pandas as pd
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
a = pd.read_pickle("train_annot.pkl")
a["kind2"] = a.kind.str.replace(r":.*", "", regex=True).str.replace("~", "")
a["VL"] = np.maximum(a.veto, a.L); a["layer"] = np.where(a.VL == 1, "вето", np.where(a.D == 0, "D=0", "0<D"))
print(pd.crosstab([a.class_name, a.kind2], [a.day, a.layer], margins=True))
print("средний D по типу ошибки и классу"); print(a.groupby(["class_name", "kind2"]).agg(n=("D", "size"), D=("D", "mean"), votes_med=("votes", "median"), veto=("veto", "mean"), conf=("confidence", "mean"), h_iou=("h_iou", "mean")).round(2))
# геометрия людей: отклонение краёв (детектор - ручной), в долях высоты/ширины ручного бокса
p = a[(a.class_name == "person") & a.hx1.notna()].copy()
hh = p.hy2 - p.hy1; hw = p.hx2 - p.hx1
p["d_top"] = (p.y1 - p.hy1) / hh; p["d_bot"] = (p.y2 - p.hy2) / hh; p["d_left"] = (p.x1 - p.hx1) / hw; p["d_right"] = (p.x2 - p.hx2) / hw
p["area_ratio"] = ((p.x2 - p.x1) * (p.y2 - p.y1)) / (hh * hw)
print(p[p.error == 1][["frame_id", "confidence", "votes", "P", "veto", "L", "h_iou", "d_top", "d_bot", "d_left", "d_right", "area_ratio", "kind", "x1", "y1", "x2", "y2"]].round(2).sort_values("h_iou").to_string())
print(p.groupby("error")[["d_top", "d_bot", "d_left", "d_right", "area_ratio", "h_iou"]].describe().T.round(2))
h = a[(a.class_name == "nude_hands") & a.hx1.notna()].copy()
hh = h.hy2 - h.hy1; hw = h.hx2 - h.hx1
h["area_ratio"] = ((h.x2 - h.x1) * (h.y2 - h.y1)) / (hh * hw); h["w"] = h.x2 - h.x1; h["hgt"] = h.y2 - h.y1
print(h.groupby("error")[["area_ratio", "h_iou", "w", "hgt", "confidence", "D"]].describe().T.round(2))
