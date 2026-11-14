import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from common import *
tr = train_table(); te = test_table()
for d in R.DAYS:
    g = tr[tr.day == d]; print(d, len(g), int(g.error.sum()), round(average_precision_score(g.error, g.score), 5))
sub = pd.read_csv(LEADER_SUB, dtype={"id": str})
tmpl = pd.read_csv(R.DATA / "sample_submission.csv", dtype={"id": str})
print("порядок id как в шаблоне:", (sub.id.values == tmpl.id.values).all(), len(sub), len(tmpl))
m = sub.merge(te[["id", "score"]], on="id", suffixes=("_file", "_mine"))
print("макс. расхождение скоров:", np.abs(m.score_file - m.score_mine).max(), len(m))
print("test классы:", te.class_name.value_counts().to_dict())
print("train классы:", tr.class_name.value_counts().to_dict())
tr.to_pickle(ROOT / "reports/leader_anatomy/train_table.pkl"); te.to_pickle(ROOT / "reports/leader_anatomy/test_table.pkl")
