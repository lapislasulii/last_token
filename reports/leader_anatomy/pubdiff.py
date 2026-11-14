"""Сравнение файлов test с известным Public. Файл усиленной позы берётся из ветки feat/sam-geometry:
  git show origin/feat/sam-geometry:submissions/pose_family_w050_on_flip_pose.csv > reports/leader_anatomy/pose_family_w050.csv
В git он не хранится."""
import numpy as np, pandas as pd
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
te = pd.read_pickle("test_table.pkl"); te["cx"] = (te.x1 + te.x2) / 2; te["zone"] = np.where(te.cx < 330, "окно", "зал")
S = ROOT / "submissions"
files = {"flip": S / "redetect_strong_ens-base-s1-s2-base_flip-s1_flip-s2_flip_veto_veto.csv", "leader": LEADER_SUB,
         "pose_w050": "pose_family_w050.csv", "rf1120": S / "redetect_rfdetr1120_family_pvote_nowin_legs_veto.csv",
         "spec": S / "redetect_person_specialist1120_family_pvote_nowin_legs_veto.csv"}
for k, f in files.items():
    te[k] = pd.read_csv(f, dtype={"id": str}).set_index("id").score.reindex(te.id).to_numpy()
    te["r_" + k] = te[k].rank(ascending=False, method="average")
print((te.leader - te.score).abs().max())
def passes(a, b):
    """пары боксов, чей взаимный порядок изменился между файлами a и b"""
    sa, sb = te[a].to_numpy(), te[b].to_numpy()
    da = np.sign(sa[:, None] - sa[None, :]); db = np.sign(sb[:, None] - sb[None, :])
    i, j = np.where(np.triu(da != db, 1))
    return i, j
for a, b in [("flip", "leader"), ("leader", "pose_w050"), ("leader", "rf1120"), ("leader", "spec")]:
    ch = (te[a] - te[b]).abs() > 1e-12
    i, j = passes(a, b)
    cls = te.class_name.to_numpy()
    pairs = pd.Series([" / ".join(sorted((cls[x], cls[y]))) for x, y in zip(i, j)]).value_counts()
    print(f"\n{a} -> {b}: изменено строк {int(ch.sum())} ({te[ch].class_name.value_counts().to_dict()}), перестановок пар {len(i)}")
    print(pairs.to_dict())
    print("средний сдвиг ранга по классам (плюс = вниз):", (te["r_" + b] - te["r_" + a]).groupby(te.class_name).mean().round(1).to_dict())
    top = lambda col: te[te["r_" + col] <= 130].class_name.value_counts().to_dict()
    print("состав верхних 130:", top(a), "->", top(b))
ch = (te.flip - te.leader).abs() > 1e-12
print(te[ch][["frame_id", "class_name", "zone", "confidence", "votes", "P", "veto", "L", "flip", "leader", "r_flip", "r_leader"]].sort_values("r_leader").round(3).to_string())
te.to_pickle("test_variants.pkl")
