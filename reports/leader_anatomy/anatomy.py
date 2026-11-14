"""Разложение потери AP лидера по парам «правильный бокс выше ошибки»."""
import itertools
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as APS
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)

a = pd.read_pickle("train_annot.pkl")
a["cx"] = (a.x1 + a.x2) / 2
a["window"] = a.cx < 330
a["vtype"] = np.where(a.veto == 1, "V:" + a.class_name, np.where(a.L == 1, "L:ноги", "-"))
a["VL"] = np.maximum(a.veto, a.L)
a["layer"] = np.where(a.VL == 1, "вето", np.where(a.D == 0, "D=0", "0<D"))

def pair_loss(g):
    """Потеря AP = (1/n_err) * sum_e (#правильных со score >= score_e)/(#всех со score >= score_e).
    Возвращает таблицу пар (правильный c, ошибка e) с долей потери."""
    s = g.score.to_numpy(); y = g.error.to_numpy(); n_err = y.sum()
    rows = []
    for e in np.where(y == 1)[0]:
        above = s >= s[e]
        r = above.sum()
        for c in np.where(above & (y == 0))[0]:
            rows.append((c, e, 1.0 / (r * n_err)))
    return pd.DataFrame(rows, columns=["c", "e", "loss"])

def within_perfect(g):
    """Идеально упорядочить внутри каждого класса, сохранив позиции класса в общей очереди."""
    s = g.score.copy()
    for c, gg in g.groupby("class_name"):
        vals = np.sort(gg.score.to_numpy())[::-1]
        order = gg.sort_values(["error", "score"], ascending=[False, False]).index
        s.loc[order] = vals
    return s

def cross_perfect(g):
    """Сохранить порядок внутри классов, найти лучшее слияние очередей классов (динамическое программирование)."""
    lists = [gg.sort_values("score", ascending=False).error.to_numpy() for _, gg in g.groupby("class_name")]
    cum = [np.concatenate([[0], np.cumsum(l)]) for l in lists]
    sizes = [len(l) for l in lists]; n_err = g.error.sum()
    best = {}
    for state in itertools.product(*[range(n + 1) for n in sizes]):
        if sum(state) == 0:
            best[state] = 0.0; continue
        r = sum(state); k = sum(c[i] for c, i in zip(cum, state)); val = -1
        for j, l in enumerate(lists):
            if state[j] > 0:
                prev = state[:j] + (state[j] - 1,) + state[j + 1:]
                gain = k / r if l[state[j] - 1] == 1 else 0.0
                val = max(val, best[prev] + gain)
        best[state] = val
    return best[tuple(sizes)] / n_err

for d in R.DAYS:
    g = a[a.day == d].reset_index(drop=True)
    ap = APS(g.error, g.score)
    p = pair_loss(g)
    print(f"\n================ {d}: боксов {len(g)}, ошибок {int(g.error.sum())}, AP {ap:.4f}, потеря {1-ap:.4f} (сумма пар {p.loss.sum():.4f})")
    p["c_class"] = g.class_name.to_numpy()[p.c]; p["e_class"] = g.class_name.to_numpy()[p.e]
    p["c_layer"] = g.layer.to_numpy()[p.c]; p["e_layer"] = g.layer.to_numpy()[p.e]
    p["c_vtype"] = g.vtype.to_numpy()[p.c]; p["c_frame"] = g.frame_id.to_numpy()[p.c]; p["e_frame"] = g.frame_id.to_numpy()[p.e]
    p["same_class"] = p.c_class == p.e_class
    print("потеря: внутри класса", round(p.loss[p.same_class].sum(), 4), " между классами", round(p.loss[~p.same_class].sum(), 4))
    print("по парам классов (строка — правильный бокс выше, столбец — ошибка ниже):")
    print(p.pivot_table(index="c_class", columns="e_class", values="loss", aggfunc="sum", fill_value=0, margins=True).round(4))
    print("по слоям (строка — слой правильного бокса, столбец — слой ошибки):")
    print(p.pivot_table(index="c_layer", columns="e_layer", values="loss", aggfunc="sum", fill_value=0, margins=True).round(4))
    print("по типу вето правильного бокса:"); print(p.groupby("c_vtype").loss.sum().round(4).to_dict())
    print("AP: идеально внутри классов, межклассовый порядок как есть:", round(APS(g.error, within_perfect(g)), 4))
    print("AP: порядок внутри классов как есть, лучшее слияние классов:", round(cross_perfect(g), 4))
    print("AP по классам отдельно:", {c: (len(gg), int(gg.error.sum()), round(APS(gg.error, gg.score), 4)) for c, gg in g.groupby("class_name")})
    print("слои: боксов / ошибок"); print(g.groupby(["layer", "class_name"]).error.agg(["size", "sum"]).T)
    print("вето по типам: сработало / из них ошибок"); print(g.groupby("vtype").error.agg(["size", "sum"]).T)
    # что если убрать отдельное вето
    for name, mask in [("чашка", (g.class_name == "cup")), ("кисть", g.class_name == "nude_hands"), ("человек", g.class_name == "person")]:
        v = np.where(mask, 0, g.veto); vl = np.maximum(v, g.L)
        person = (g.class_name == "person") & (g.cx >= 330)
        dn = np.where(person, (g.votes + g.P) / 7, g.D)
        print(f"  без вето «{name}»: AP {APS(g.error, (1 - g.confidence + dn + 2 * vl) / 4):.4f}")
    person = (g.class_name == "person") & (g.cx >= 330); dn = np.where(person, (g.votes + g.P) / 7, g.D)
    print(f"  без флага ног: AP {APS(g.error, (1 - g.confidence + dn + 2 * g.veto) / 4):.4f}")
    print(f"  без вето и ног совсем: AP {APS(g.error, (1 - g.confidence + dn) / 2):.4f}")
    # кадры
    fr = pd.DataFrame({"потеря_как_кадр_ошибки": p.groupby("e_frame").loss.sum(), "потеря_как_кадр_правильного": p.groupby("c_frame").loss.sum()}).fillna(0)
    fr["боксов"] = g.groupby("frame_id").size(); fr["ошибок"] = g.groupby("frame_id").error.sum()
    print(fr.sort_values("потеря_как_кадр_ошибки", ascending=False).round(4).head(8))
    # список ошибок с наибольшей потерей
    e_loss = p.groupby("e").loss.sum()
    g["loss"] = e_loss.reindex(g.index).fillna(0)
    g["rank"] = g.score.rank(ascending=False, method="max").astype(int)
    cols = ["frame_id", "class_name", "confidence", "votes", "P", "veto", "L", "score", "rank", "kind", "h_iou", "loss", "window"]
    print("ошибки с наибольшей потерей:"); print(g[g.error == 1].sort_values("loss", ascending=False)[cols].head(22).round(3).to_string())
    c_loss = p.groupby("c").loss.sum(); g["closs"] = c_loss.reindex(g.index).fillna(0)
    print("правильные боксы, дающие наибольшую потерю:"); print(g[g.error == 0].sort_values("closs", ascending=False)[cols[:-2] + ["closs", "window"]].head(15).round(3).to_string())
    g.to_pickle(f"anat_{d}.pkl")
