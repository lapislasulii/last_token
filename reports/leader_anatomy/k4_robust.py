import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as APS
from variants import *
import person_vote as PV
tr["К4"] = k4(tr); te["К4"] = k4(te)
print("== К4: парный bootstrap по кадрам")
for d in R.DAYS:
    m = tr.day == d; diffs = PV.frame_bootstrap(tr[m], tr.score[m], tr["К4"][m])
    print(d, f"средний прирост {diffs.mean():+.4f}, 5–95% [{np.quantile(diffs,.05):+.4f}, {np.quantile(diffs,.95):+.4f}], доля повторов с приростом {(diffs>0).mean():.2f}")
print("== кого поднимает К4 на train: кисти без вето с >=3 голосами"); h = tr[(tr.class_name == "nude_hands") & (tr.VL == 0) & (tr.votes >= 3)]
print(h.groupby("day").error.agg(["size", "sum"]).T, " кадров:", h.frame_id.nunique())
print(h[h.error == 0][["frame_id", "confidence", "votes", "h_iou", "score"]])
print("== кого они обгоняют на train (боксы без вето, которые были выше хотя бы одной поднятой кисти и стали ниже)")
for d in R.DAYS:
    g = tr[tr.day == d]; hh = g[(g.class_name == "nude_hands") & (g.VL == 0) & (g.votes >= 3)]
    passed = g[(g.VL == 0) & ~g.index.isin(hh.index) & (g.score > hh.score.min())]
    print(d, passed.groupby("class_name").error.agg(["size", "sum"]).T.to_dict())
print("== test: что меняется")
ch = np.abs(te["К4"] - te.score) > 1e-12; print("строк изменено:", int(ch.sum()), "из", len(te), "; на train:", int((np.abs(tr["К4"] - tr.score) > 1e-12).sum()), "из", len(tr))
hh = te[ch]; passed = te[(te.VL == 0) & ~ch & (te.score > hh.score.min())]
print("обгоняют на test:", passed.class_name.value_counts().to_dict(), " по голосам:", passed.vb.value_counts().to_dict())
r0 = te.score.rank(ascending=False); r1 = te["К4"].rank(ascending=False)
print("ранги поднятых кистей: было", int(r0[ch].min()), "–", int(r0[ch].max()), " стало", int(r1[ch].min()), "–", int(r1[ch].max()), " Spearman с лидером:", round(pd.Series(te.score).corr(pd.Series(te["К4"]), method="spearman"), 4))
print("\n== варианты, придуманные ПОСЛЕ просмотра результатов (только для понимания плато)")
def lift(df, mask): return np.where(mask & (df.VL == 0), 0.45 + df.score / 10, df.score)
post = {
 "кисти >=2 голосов": lambda df, fit=None: lift(df, (df.class_name == "nude_hands") & (df.votes >= 2)),
 "кисти >=4 голосов": lambda df, fit=None: lift(df, (df.class_name == "nude_hands") & (df.votes >= 4)),
 "кисти >=5 голосов": lambda df, fit=None: lift(df, (df.class_name == "nude_hands") & (df.votes >= 5)),
 "кисти = 6 голосов": lambda df, fit=None: lift(df, (df.class_name == "nude_hands") & (df.votes >= 6)),
 "кисти >=1 голоса": lambda df, fit=None: lift(df, (df.class_name == "nude_hands") & (df.votes >= 1)),
 "все классы >=3 голосов": lambda df, fit=None: lift(df, df.votes >= 3),
 "кисти и чашки >=3": lambda df, fit=None: lift(df, df.class_name.isin(["nude_hands", "cup"]) & (df.votes >= 3)),
 "кисти +0.10 при >=3": lambda df, fit=None: np.where((df.class_name == "nude_hands") & (df.VL == 0) & (df.votes >= 3), df.score + 0.10, df.score),
 "кисти +0.05 при >=3": lambda df, fit=None: np.where((df.class_name == "nude_hands") & (df.VL == 0) & (df.votes >= 3), df.score + 0.05, df.score),
 "кисти: +0.05 всем без вето": lambda df, fit=None: np.where((df.class_name == "nude_hands") & (df.VL == 0), df.score + 0.05, df.score),
 "люди зал: без голоса YOLO, P=1 как 3 голоса": lambda df, fit=None: df.score,
}
for name, fn in post.items():
    report(name, oof(fn))
tmpl = pd.read_csv(R.DATA / "sample_submission.csv", dtype={"id": str})
out = tmpl[["id"]].merge(te[["id"]].assign(score=te["К4"].to_numpy()), on="id", validate="one_to_one")
assert (out.id.values == tmpl.id.values).all() and np.isfinite(out.score).all() and out.score.between(0, 1).all() and len(out) == 362
import os
path = ROOT / "submissions" / "leader_hands3_under_veto.csv"
if not path.exists(): out.to_csv(path, index=False); print("записан", path)
oofp = ROOT / "oof" / "leader_hands3_under_veto.csv"
if not oofp.exists(): tr[["id"]].assign(score=tr["К4"].to_numpy()).to_csv(oofp, index=False)
# тестовый кадр без позы
pose = pd.read_csv(PV.VETO / "test_pose.csv"); miss = set(te.frame_id) - set(pose.frame_id); print("кадр test без строк позы:", miss); print(te[te.frame_id.isin(miss)][["id", "class_name", "confidence", "votes", "veto", "P", "L", "score"]])
