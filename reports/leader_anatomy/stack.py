import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from variants import *
def X(df):
    cols = {}
    for c in R.CLASSES:
        cols["is_" + c] = (df.class_name == c).astype(float); cols["D_" + c] = np.where(df.class_name == c, df.votes / 6, 0.0)
    cols["P_hall"] = np.where(df.grp.str.startswith("person-зал"), df.P, 0.0); cols["VL"] = df.VL; cols["unc"] = 1 - df.confidence
    return pd.DataFrame(cols, index=df.index)
def k6(df, fit):
    m = LogisticRegression(C=0.3, max_iter=2000).fit(X(fit), fit.error); k6.coef = dict(zip(X(fit).columns, m.coef_[0].round(2)))
    return m.predict_proba(X(df))[:, 1]
s = oof(k6); report("К6 склейка логрегом", s); print(k6.coef)
