import numpy as np, pandas as pd, hashlib
from sklearn.metrics import average_precision_score as APS
from variants import *
S = ROOT / "submissions"
flip_file = S / "redetect_strong_ens-base-s1-s2-base_flip-s1_flip-s2_flip_veto_veto.csv"
# лидер без позы и ног на train (это и есть «отражение»)
tr["flip"] = (1 - tr.confidence + tr.D + 2 * tr.veto) / 4
te["flip"] = pd.read_csv(flip_file, dtype={"id": str}).set_index("id").score.reindex(te.id).to_numpy()
assert np.abs(te.flip - (1 - te.confidence + te.D + 2 * te.veto) / 4).max() < 1e-9
def k4_on(df, base): return np.where((df.class_name == "nude_hands") & (df.veto == 0) & (df.votes >= 3), 0.45 + df[base] / 10, df[base])
tr["k4flip"] = k4_on(tr, "flip"); te["k4flip"] = k4_on(te, "flip")
for name in ["score", "flip", "К4", "k4flip"]:
    if name == "К4": tr[name] = k4(tr); te[name] = k4(te)
    print(name, [round(APS(tr.error[tr.day == d], tr[name][tr.day == d]), 5) for d in R.DAYS])
tmpl = pd.read_csv(R.DATA / "sample_submission.csv", dtype={"id": str})
p = S / "diagnostic_flip_hands3_under_veto.csv"
if not p.exists():
    out = tmpl[["id"]].merge(te[["id"]].assign(score=te.k4flip.to_numpy()), on="id", validate="one_to_one"); assert (out.id.values == tmpl.id.values).all() and out.score.between(0, 1).all(); out.to_csv(p, index=False)
for f in [LEADER_SUB, flip_file, S / "leader_hands3_under_veto.csv", p]:
    b = open(f, "rb").read(); d = pd.read_csv(f); print(f.name, len(b), "байт", hashlib.sha256(b).hexdigest()[:16], "строк", len(d), "порядок id как в шаблоне:", (d.id.astype(str).values == tmpl.id.values).all(), "уникальных скоров", d.score.nunique())
a = pd.read_csv(S / "leader_hands3_under_veto.csv"); l = pd.read_csv(LEADER_SUB); print("К4 против лидера: изменено строк", int((np.abs(a.score - l.score) > 1e-12).sum()))
# таблица по боксам train для отчёта
cols = ["id", "frame_id", "day", "class_name", "confidence", "x1", "y1", "x2", "y2", "error", "votes", "P", "veto", "L", "score", "kind", "h_iou", "К4"]
tr.rename(columns={})[cols].rename(columns={"score": "leader", "К4": "hands3_under_veto"}).to_csv("train_boxes.csv", index=False)
# сводка для отчёта: нижняя часть очереди
low = tr[(tr.VL == 0) & (tr.votes <= 2)]
print("без вето и не более 2 голосов:", len(low), "ошибок", int(low.error.sum())); print(low[low.error == 1].groupby(["day", "grp", "kind"]).size())
low0 = tr[(tr.VL == 0) & (tr.votes == 0)]; print("без вето и 0 голосов:", low0.groupby("day").error.agg(["size", "sum"]).to_dict("index"))
print("test: без вето и 0 голосов:", int(((te.VL == 0) & (te.votes == 0)).sum()), te[(te.VL == 0) & (te.votes == 0)].class_name.value_counts().to_dict(), "; не более 2 голосов:", int(((te.VL == 0) & (te.votes <= 2)).sum()))
print("train слои по дням:", {d: {"вето": int((g.VL == 1).sum()), "0 голосов": int(((g.VL == 0) & (g.votes == 0)).sum()), "1-6": int(((g.VL == 0) & (g.votes > 0)).sum())} for d, g in tr.groupby("day")}, "test:", {"вето": int((te.VL == 1).sum()), "0 голосов": int(((te.VL == 0) & (te.votes == 0)).sum()), "1-6": int(((te.VL == 0) & (te.votes > 0)).sum())})
# доли возражений судей без обучения (одна и та же функция на train и test)
for name, df in (("train", tr), ("test", te)):
    hall = df[df.grp.str.startswith("person-зал")]
    print(name, "поза возражает (люди в зале):", round(hall.P.mean(), 2), "вето человек:", round(df[df.class_name == "person"].veto.mean(), 3), "ноги:", round(df[df.class_name == "person"].L.mean(), 3), "вето кисть:", round(df[df.class_name == "nude_hands"].veto.mean(), 2), "вето чашка:", round(df[df.class_name == "cup"].veto.mean(), 2), "люди у окна, доля:", round((df[df.class_name == "person"].grp == "person-окно").mean(), 2), "YOLO >=3 голосов по классам:", (df.votes >= 3).groupby(df.class_name).mean().round(2).to_dict())
