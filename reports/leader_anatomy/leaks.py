import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as APS, roc_auc_score as AUC
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
tr = pd.read_pickle("train_annot.pkl"); te = pd.read_pickle("test_table.pkl")
raw = pd.read_csv(R.DATA / "train.csv", dtype={"id": str}); rawte = pd.read_csv(R.DATA / "test.csv", dtype={"id": str})
st = pd.read_csv(R.DATA / "train_stream_predictions.csv", dtype={"detection_id": str}); stt = pd.read_csv(R.DATA / "test_stream_predictions.csv", dtype={"detection_id": str})
print("train.csv отсортирован по id:", raw.id.is_monotonic_increasing, " test:", rawte.id.is_monotonic_increasing)
print("train id в потоке:", raw.id.isin(st.detection_id).mean(), "test:", rawte.id.isin(stt.detection_id).mean())
# все ли детекции потока на целевых кадрах попали в train.csv
tf = set(raw.frame_id); s_t = st[st.frame_id.isin(tf)]
print("детекций потока на целевых кадрах train:", len(s_t), "из них в train.csv:", s_t.detection_id.isin(raw.id).sum(), "классы вне:", s_t[~s_t.detection_id.isin(raw.id)].class_name.value_counts().to_dict())
tf = set(rawte.frame_id); s_t = stt[stt.frame_id.isin(tf)]
print("детекций потока на целевых кадрах test:", len(s_t), "из них в test.csv:", s_t.detection_id.isin(rawte.id).sum(), "классы вне:", s_t[~s_t.detection_id.isin(rawte.id)].class_name.value_counts().to_dict())
# позиция в потоке внутри кадра
st["pos"] = st.groupby("frame_id").cumcount(); st["n"] = st.groupby("frame_id").pos.transform("max") + 1
st["pos_cls"] = st.groupby(["frame_id", "class_name"]).cumcount()
st["sorted_conf"] = st.groupby("frame_id").confidence.transform(lambda x: x.is_monotonic_decreasing)
print("поток отсортирован по уверенности внутри кадра (доля кадров):", st.groupby("frame_id").sorted_conf.first().mean())
m = tr.merge(st[["detection_id", "pos", "n", "pos_cls"]], left_on="id", right_on="detection_id")
m["rowpos"] = raw.reset_index().set_index("id")["index"].reindex(m.id).to_numpy()
m["id_int"] = m.id.apply(lambda s: int(s[:8], 16))
for col in ["pos", "pos_cls", "rowpos", "id_int", "n"]:
    print(col, "AUC по дням:", [round(AUC(g.error, g[col]), 3) for _, g in m.groupby("day")], "внутри классов:", {c: round(AUC(g.error, g[col]), 3) for c, g in m.groupby("class_name")})
# десятичные знаки
for col in ["confidence", "x1", "y1", "x2", "y2"]:
    frac = (m[col] * 10) % 1
    print(col, "дробная часть после 1 знака:", frac.round(6).value_counts().head(3).to_dict())
m["conf2"] = (m.confidence * 100).round().astype(int)
print(m.groupby("class_name").confidence.describe().round(2))
# дубли: боксы одного класса с IoU>0.5 между собой в кадре
print("timestamp ms уникальные:", pd.read_csv(R.DATA / "train_frames.csv").timestamp.str[-12:-6].value_counts().head(3).to_dict())
mf = pd.read_csv(R.DATA / "machine_frames.csv"); print(mf.columns.tolist()); mf["day"] = pd.to_datetime(mf.timestamp, utc=True, format="mixed").dt.strftime("%Y%m%d"); print(mf.day.value_counts().sort_index().to_dict())
print(pd.read_csv(R.DATA / "test_frames.csv").head(3)); print(open(R.DATA / "MACHINE_POOL.txt").read()[:1500])
