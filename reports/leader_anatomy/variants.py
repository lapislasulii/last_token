import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as APS
from common import *
tr = pd.read_pickle("train_annot.pkl"); te = pd.read_pickle("test_table.pkl")
def prep(df):
    df = df.copy(); df["cx"] = (df.x1 + df.x2) / 2; df["VL"] = np.maximum(df.veto, df.L)
    zone = np.where(df.cx < 330, "окно", "зал")
    df["grp"] = np.where(df.class_name == "person", np.where(zone == "окно", "person-окно", "person-зал-P" + df.P.astype(int).astype(str)), df.class_name)
    df["vb"] = pd.cut(df.votes, [-1, 0, 2, 5, 6], labels=["0", "1-2", "3-5", "6"]).astype(str)
    gate = (df.class_name == "person") & (df.cx >= 330)
    df["Dp"] = np.where(gate, (df.votes + df.P) / 7, df.D)
    return df
tr, te = prep(tr), prep(te)
def k1(df, fit=None): return (0.25 * (1 - df.confidence) + df.Dp + 2 * df.VL) / 3.25
def k3(df, fit):
    f = fit[fit.VL == 0]; n = f.groupby(["grp", "vb"]).error.size(); e = f.groupby(["grp", "vb"]).error.sum()
    key = list(zip(df.grp, df.vb)); r = np.array([(e.get(k, 0) + 1) / (n.get(k, 0) + 2) for k in key])
    return np.where(df.VL == 1, 1 + df.score, r + 0.05 * df.score)
def k4(df, fit=None): return np.where((df.class_name == "nude_hands") & (df.VL == 0) & (df.votes >= 3), 0.45 + df.score / 10, df.score)
VAR = {"К1": k1, "К3": k3, "К4": k4}
def oof(fn, data=tr):
    s = pd.Series(0.0, index=data.index)
    for d in R.DAYS:
        s[data.day == d] = np.asarray(fn(data[data.day == d], data[data.day != d]))
    return s
def report(name, s, data=tr):
    aps = [APS(data.error[data.day == d], s[data.day == d]) for d in R.DAYS]; base = [APS(data.error[data.day == d], data.score[data.day == d]) for d in R.DAYS]
    loo = []
    for fid in data.frame_id.unique():
        m = data.frame_id != fid
        loo.append(np.mean([APS(data.error[m & (data.day == d)], s[m & (data.day == d)]) - APS(data.error[m & (data.day == d)], data.score[m & (data.day == d)]) for d in R.DAYS]))
    ok = min(np.array(aps) - np.array(base)) >= -0.005 and np.mean(aps) - np.mean(base) >= 0.003 and min(loo) > 0
    print(f"{name:28s} {aps[0]:.5f} / {aps[1]:.5f}  прирост {aps[0]-base[0]:+.5f} / {aps[1]-base[1]:+.5f}  среднее {np.mean(aps)-np.mean(base):+.5f}  мин. без кадра {min(loo):+.5f}  критерий: {'ПРОШЁЛ' if ok else 'нет'}")
    return aps
if __name__ == "__main__":
    for name, fn in VAR.items():
        s = oof(fn); report(name, s); tr[name] = s; te[name] = np.asarray(fn(te, tr))
    tr.to_pickle("train_var.pkl"); te.to_pickle("test_var.pkl")
