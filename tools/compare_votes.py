"""Новые участники ансамбля против лидера: та же формула, больше голосов. Без обучения.

Формула лидера (tools/person_vote.py submit --skip-window --legs, Public 0.92465):
  score = (1 - confidence + D' + 2 * max(V, L)) / 4
  D  - доля участников YOLO, у которых бокс заказчика не нашёл пару один к одному
       (тот же класс, IoU >= 0.6, венгерский алгоритм; боксы участника с conf >= 0.05);
  D' - у людей в зале (центр x >= 330) (n * D + P) / (n + 1), P - голос pose-модели; у остальных D' = D;
  V  - вето экспертов, L - флаг видимых ног (outputs/expert_veto/).
Новые участники просто добавляются в D: n растёт, формула не меняется.

Голоса: train - дневные модели, обученные на другом дне (pred_day_<день обучения>[_<участник>][_flip].csv),
test - pred_all[_<участник>][_flip].csv; всё в outputs/redetect_<tag>/.

Что считается (каждая таблица печатается в markdown и сохраняется в CSV в папке --out):
  1. проверка: опора (или опора + новые, если их состав равен шести участникам лидера) воспроизводит
     опубликованный CSV лидера (макс. расхождение < 1e-9) и опубликованные AP train 0.92579 / 0.92565;
  2. test: строки, где опорные молчат (D = 0, V = 0, L = 0), получившие возражение новых, по классам;
  3. test: сдвиги в очереди больше чем на 20 мест, кадры, классы вверх и вниз;
  4. test: Spearman с опорой, строки с одинаковым score до и после;
  5. train по дням: AP, исправленные и испорченные пары «ошибка ниже верного», минимум при исключении кадра;
  6. ворота: строки train, где опорные молчат, с возражением новых; критерий допуска;
  7. новый score test в отдельный CSV (id, score) с проверкой 362 id, конечности и диапазона [0, 1].
Если предсказаний новых участников для одного из сплитов ещё нет, разделы этого сплита пропускаются.

Команды (из корня репозитория):
  python tools/compare_votes.py --out outputs/compare_votes_leader                 # только проверка лидера
  python tools/compare_votes.py --base base s1 base_flip s1_flip --new s2 s2_flip --out outputs/compare_votes_sim
  python tools/compare_votes.py --new s3 s3_flip --out outputs/compare_votes_s3
Папка --out должна быть новой или пустой: существующие файлы не перезаписываются. В Kaggle ничего не уходит.
"""
import argparse
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import person_vote as PV
import redetect as R
import weak_spots as W

ROOT = Path(__file__).resolve().parents[1]
LEADER_MEMBERS = ["base", "s1", "s2", "base_flip", "s1_flip", "s2_flip"]
LEADER_CSV = ("origin/main:submissions/"
              "redetect_strong_ens-base-s1-s2-base_flip-s1_flip-s2_flip_pvote_nowin_legs_veto.csv")
PUBLISHED_AP = (0.92579, 0.92565)   # AP лидера на train по дням 25.10 / 26.10
MATCH_TOL = 1e-9                    # допуск пересборки опубликованного CSV
AP_TOL = 5e-6                       # опубликованные AP округлены до 5 знаков
FORMULA_TOL = 1e-12                 # совпадение с person_vote.scores
SHIFT = 20                          # «большой сдвиг» в очереди, мест
GATE_MIN_ROWS, GATE_MIN_SHARE = 8, 0.40
N_TEST = 362


# ---------------------------------------------------------------- чистые функции (покрыты тестами)
def votes_matrix(ids, frames):
    """Голоса участников (участник × строка): 1 - у бокса нет пары один к одному у этого участника."""
    out = []
    for frame in frames:
        matched = frame.set_index("id").matched.reindex(ids)
        if matched.isna().any():
            raise ValueError(f"у участника нет {int(matched.isna().sum())} строк")
        out.append((~matched.astype(bool)).to_numpy(dtype=float))
    return np.stack(out) if out else np.zeros((0, len(ids)))


def leader_score(confidence, votes, n, P, veto, L, hall_person):
    """Формула лидера для n участников (W.formula: D' = (votes + P) / (n + 1) у людей в зале)."""
    return np.asarray(W.formula(1 - np.asarray(confidence, dtype=float), votes, n, P, veto, L, hall_person),
                      dtype=float)


def queue_rank(score):
    """Место в очереди: 1 - самый подозрительный бокс (наибольший score); ничьи - среднее место."""
    return pd.Series(np.asarray(score, dtype=float)).rank(ascending=False, method="average").to_numpy()


def pair_changes(error, old, new):
    """Пары (ошибка, верный бокс) одного дня. Состояние пары - знак (score ошибки - score верного):
    -1 ошибка ниже верного, 0 ничья, +1 ошибка выше. Исправлена - состояние выросло, испорчена - упало.
    Возвращает (исправлено, испорчено, всего пар, ошибка ниже верного до, после)."""
    error = np.asarray(error, dtype=bool)
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    before = np.sign(old[error][:, None] - old[~error][None, :])
    after = np.sign(new[error][:, None] - new[~error][None, :])
    return (int((after > before).sum()), int((after < before).sum()), int(before.size),
            int((before < 0).sum()), int((after < 0).sum()))


def tied_rows(score, decimals=12):
    """Сколько строк делят свой score хотя бы с одной другой строкой."""
    return int(pd.Series(np.round(np.asarray(score, dtype=float), decimals)).duplicated(keep=False).sum())


def gate(silent, days):
    """Ворота по строкам train, где опорные молчат. silent: столбцы day, objected (bool), error.

    Допуск: всего по дням строк с возражением >= GATE_MIN_ROWS; доля ошибок среди них (по обоим дням) >=
    GATE_MIN_SHARE; знак одинаков в оба дня - в каждом дне доля ошибок среди строк с возражением выше доли
    ошибок среди всех молчащих строк этого дня (день без строк с возражением ворота не проходит).
    Возвращает (таблица, пройдены, причины отказа)."""
    rows, lifts = [], []
    for day in list(days) + ["оба дня"]:
        part = silent if day == "оба дня" else silent[silent.day == day]
        hit = part[part.objected.astype(bool)]
        base_rate = part.error.mean() if len(part) else np.nan
        share = hit.error.mean() if len(hit) else np.nan
        if day != "оба дня":
            lifts.append(share - base_rate)
        rows.append({"день": day, "молчащих строк": len(part), "ошибок среди молчащих": int(part.error.sum()),
                     "доля ошибок среди молчащих": round(base_rate, 4),
                     "с возражением новых": len(hit), "из них ошибок": int(hit.error.sum()),
                     "доля ошибок с возражением": round(share, 4), "разница с базой": round(share - base_rate, 4)})
    total = rows[-1]
    reasons = []
    if total["с возражением новых"] < GATE_MIN_ROWS:
        reasons.append(f"строк с возражением {total['с возражением новых']} < {GATE_MIN_ROWS}")
    if not total["доля ошибок с возражением"] >= GATE_MIN_SHARE:   # nan тоже не проходит
        reasons.append(f"доля ошибок {total['доля ошибок с возражением']} < {GATE_MIN_SHARE}")
    if not all(np.isfinite(x) and x > 0 for x in lifts):
        reasons.append("разница с базой не положительна в оба дня")
    return pd.DataFrame(rows), not reasons, reasons


# ---------------------------------------------------------------- данные
def load_rows(split):
    if split == "train":
        rows = R.load("train.csv", dtype={"id": str})
        rows = rows[rows.class_name != "table"].copy()   # как в person_vote.evaluate
        rows["day"] = rows.frame_id.map(R.frame_day("train"))
        return rows
    return R.load("test.csv", dtype={"id": str})


def pred_names(split):
    return [f"day_{d}" for d in R.DAYS] if split == "train" else ["all"]


def missing_preds(split, members):
    return [R.pred_path(name, m) for m in members for name in pred_names(split) if not R.pred_path(name, m).exists()]


def member_frames(split, rows, members):
    if split == "train":
        return [R.oof_features(rows, m) for m in members]
    return [rows.merge(R.agreement_features(rows, pd.read_csv(R.pred_path("all", m))), on="id") for m in members]


def build_table(split, base, new):
    """Строки сплита с сигналами лидера, голосами опорных и новых, скорами s_base и s_new."""
    rows = load_rows(split)
    base_frames, new_frames = member_frames(split, rows, base), member_frames(split, rows, new)
    df = PV.add_signals(rows, split, base_frames)
    if df.veto.isna().any():
        raise ValueError(f"{split}: нет вето у {int(df.veto.isna().sum())} строк")
    df["hall_person"] = ((df.class_name == "person") & ~W.in_window(df.x1, df.x2)).to_numpy()
    vb, vn = votes_matrix(df.id, base_frames), votes_matrix(df.id, new_frames)
    assert np.array_equal(vb.sum(axis=0), df.votes.to_numpy()), "голоса разошлись с person_vote.add_signals"
    df["votes_base"], df["votes_new"] = vb.sum(axis=0), vn.sum(axis=0)
    df["s_base"] = leader_score(df.confidence, df.votes_base, len(base), df.P, df.veto, df.L, df.hall_person)
    _, check = PV.scores(df, legs=True, skip_window=True)
    gap = float(np.abs(check.to_numpy() - df.s_base.to_numpy()).max())
    assert gap <= FORMULA_TOL, f"{split}: формула разошлась с person_vote.scores на {gap:.1e}"
    df["s_new"] = leader_score(df.confidence, df.votes_base + df.votes_new, len(base) + len(new),
                               df.P, df.veto, df.L, df.hall_person)
    df["silent"] = (df.votes_base == 0) & (df.veto == 0) & (df.L == 0)
    df["objected"] = df.votes_new > 0
    df["all_new_object"] = (df.votes_new == len(new)) & (len(new) > 0)
    return df


def read_leader(spec):
    """Опубликованный CSV лидера: путь к файлу или <ревизия>:<путь> из git (без checkout)."""
    if ":" in spec and not re.match(r"^[A-Za-z]:[\\/]", spec):
        blob = subprocess.run(["git", "rev-parse", spec], cwd=ROOT, check=True, capture_output=True, text=True)
        data = subprocess.run(["git", "show", spec], cwd=ROOT, check=True, capture_output=True).stdout
        return pd.read_csv(io.BytesIO(data), dtype={"id": str}), f"{spec} (blob {blob.stdout.strip()[:12]})"
    path = Path(spec) if Path(spec).is_absolute() else ROOT / spec
    return pd.read_csv(path, dtype={"id": str}), str(path)


# ---------------------------------------------------------------- отчёт
class Report:
    """Печатает разделы в markdown, собирает report.md и сохраняет каждую таблицу в CSV."""

    def __init__(self, out):
        self.out, self.lines = out, []

    def text(self, line=""):
        print(line, flush=True)
        self.lines.append(line)

    def table(self, title, df, name):
        self.text(f"\n### {title}\n")
        self.text(markdown(df))
        path = self.out / f"{name}.csv"
        df.to_csv(path, index=False)
        self.text(f"\nCSV: `{show(path)}`")

    def save(self):
        path = self.out / "report.md"
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"\nОтчёт: {show(path)}")


def show(path):
    """Путь для отчёта: относительно корня репозитория, если он внутри него."""
    path = Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def markdown(df):
    cells = [[str(c) for c in df.columns]] + [["" if pd.isna(v) else str(v) for v in row] for row in df.itertuples(index=False)]
    lines = ["| " + " | ".join(r) + " |" for r in cells]
    lines.insert(1, "|" + "|".join("---" for _ in df.columns) + "|")
    return "\n".join(lines)


def ap_days(df, col):
    return W.day_ap(df, pd.Series(df[col].to_numpy(dtype=float), index=df.index))


# ---------------------------------------------------------------- разделы
def section_check(rep, test, train, base, new, leader_spec):
    rows = []
    sets = [("опорные", base, "s_base")] + ([("опорные + новые", base + new, "s_new")] if new else [])
    for name, members, col in sets:
        if sorted(members) != sorted(LEADER_MEMBERS):
            continue
        if test is not None:
            leader, source = read_leader(leader_spec)
            assert len(leader) == N_TEST and leader.id.is_unique, f"в CSV лидера {len(leader)} строк"
            merged = test[["id", col]].merge(leader, on="id", validate="one_to_one")
            assert len(merged) == len(test) == N_TEST, "id test и CSV лидера не совпадают"
            gap = float(np.abs(merged[col] - merged.score).max())
            rows.append({"проверка": f"test, {name}: макс. расхождение с опубликованным CSV", "значение": f"{gap:.1e}",
                         "норма": f"< {MATCH_TOL:.0e}", "итог": "да" if gap < MATCH_TOL else "НЕТ"})
            rep.text(f"CSV лидера: {source}")
        if train is not None:
            for day, value, published in zip(R.DAYS, ap_days(train, col), PUBLISHED_AP):
                ok = abs(value - published) <= AP_TOL
                rows.append({"проверка": f"train {day}, {name}: AP", "значение": f"{value:.5f}",
                             "норма": f"{published} ± {AP_TOL:.0e}", "итог": "да" if ok else "НЕТ"})
    if not rows:
        rep.text(f"Состав ни опорных, ни опорных + новых не равен {' '.join(LEADER_MEMBERS)}: проверка не применима.")
        return True
    table = pd.DataFrame(rows)
    rep.table("1. Проверка: лидер воспроизводится", table, "check")
    return bool((table.итог == "да").all())


def section_test(rep, test, base, new, summary):
    silent = test[test.silent]
    by_class = silent.groupby("class_name").agg(**{"молчащих строк": ("id", "size"),
                                                   "с возражением новых": ("objected", "sum"),
                                                   "против все новые": ("all_new_object", "sum")}).reset_index()
    by_class = pd.concat([by_class, pd.DataFrame([{"class_name": "всего", "молчащих строк": len(silent),
                                                   "с возражением новых": int(silent.objected.sum()),
                                                   "против все новые": int(silent.all_new_object.sum())}])],
                         ignore_index=True).rename(columns={"class_name": "класс"})
    by_class["доля"] = (by_class["с возражением новых"] / by_class["молчащих строк"]).round(4)
    rep.table(f"2. Test: опорные молчат (D = 0, V = 0, L = 0), возражение хотя бы одного из {' '.join(new)}",
              by_class, "test_silent_by_class")

    df = test.copy()
    df["место до"], df["место после"] = queue_rank(df.s_base), queue_rank(df.s_new)
    df["сдвиг"] = df["место до"] - df["место после"]           # > 0 - строка поднялась к началу очереди
    moved = df[np.abs(df["сдвиг"]) > SHIFT]
    rows = []
    for cls, part in df.groupby("class_name"):
        up, down = part[part["сдвиг"] > SHIFT], part[part["сдвиг"] < -SHIFT]
        rows.append({"класс": cls, "строк": len(part), f"поднялись > {SHIFT}": len(up),
                     "средний подъём": round(float(up["сдвиг"].mean()), 1) if len(up) else np.nan,
                     f"опустились > {SHIFT}": len(down),
                     "средний спуск": round(float(-down["сдвиг"].mean()), 1) if len(down) else np.nan,
                     "средний сдвиг всех строк": round(float(part["сдвиг"].mean()), 2)})
    rep.text(f"\nTest: сдвинулись больше чем на {SHIFT} мест: {len(moved)} строк на {moved.frame_id.nunique()} кадрах "
             f"(сдвиг > 0 - вверх, к началу очереди).")
    rep.table("3. Test: сдвиги в очереди по классам", pd.DataFrame(rows), "test_rank_shift_by_class")
    cols = ["id", "frame_id", "class_name", "confidence", "votes_base", "votes_new", "P", "veto", "L",
            "s_base", "s_new", "место до", "место после", "сдвиг"]
    path = rep.out / "test_rank_shift_rows.csv"
    moved.sort_values("сдвиг", ascending=False)[cols].to_csv(path, index=False)
    rep.text(f"Строки со сдвигом > {SHIFT}: `{show(path)}`")

    rho = float(spearmanr(df.s_base, df.s_new).statistic)
    ties_b, ties_n = tied_rows(df.s_base), tied_rows(df.s_new)
    rep.text(f"\n### 4. Test: Spearman с опорой {rho:.5f}; строк с одинаковым score: до {ties_b}, после {ties_n}")
    summary += [
        ("test: молчащих строк опорных", len(silent), "", ""),
        ("test: из них с возражением новых", "", int(silent.objected.sum()),
         f"{silent.objected.mean():.1%}" if len(silent) else ""),
        (f"test: сдвиг > {SHIFT} мест (строк / кадров)", "", f"{len(moved)} / {moved.frame_id.nunique()}", ""),
        ("test: Spearman с опорой", "1", f"{rho:.5f}", ""),
        ("test: строк с одинаковым score", ties_b, ties_n, f"{ties_n - ties_b:+d}"),
    ]


def section_train(rep, train, summary):
    rows = []
    for day, ap_b, ap_n in zip(R.DAYS, ap_days(train, "s_base"), ap_days(train, "s_new")):
        part = train[train.day == day]
        fixed, broken, total, below_b, below_n = pair_changes(part.error, part.s_base, part.s_new)
        rows.append({"день": day, "строк": len(part), "ошибок": int(part.error.sum()), "AP опора": round(ap_b, 5),
                     "AP опора + новые": round(ap_n, 5), "разница": round(ap_n - ap_b, 5),
                     "пар всего": total, "ошибка ниже верного до": below_b, "после": below_n,
                     "исправлено пар": fixed, "испорчено пар": broken})
    table = pd.DataFrame(rows)
    mean_b, mean_n = float(table["AP опора"].mean()), float(table["AP опора + новые"].mean())
    worst, idx = W.leave_one_frame(train, train.s_new, train.s_base)
    frame = train.frame_id.unique()[idx]
    rep.table("5. Train: AP по дням и пары «ошибка ниже верного» (все пары ошибка × верный бокс внутри дня)",
              table, "train_ap")
    rep.text(f"\nСреднее AP: опора {mean_b:.5f}, опора + новые {mean_n:.5f}, разница {mean_n - mean_b:+.5f}. "
             f"Минимальный прирост среднего AP при исключении одного кадра: {worst:+.5f} (кадр {frame}).")
    for row in rows:
        summary.append((f"train {row['день']}: AP", f"{row['AP опора']:.5f}", f"{row['AP опора + новые']:.5f}",
                        f"{row['разница']:+.5f}"))
    summary += [
        ("train: среднее AP", f"{mean_b:.5f}", f"{mean_n:.5f}", f"{mean_n - mean_b:+.5f}"),
        ("train: пар «ошибка ниже верного»", int(table["ошибка ниже верного до"].sum()),
         int(table["после"].sum()),
         f"исправлено {int(table['исправлено пар'].sum())}, испорчено {int(table['испорчено пар'].sum())}"),
        ("train: мин. прирост среднего AP без одного кадра", "", f"{worst:+.5f}", f"кадр {frame}"),
    ]


def section_gate(rep, train, new, summary):
    table, passed, reasons = gate(train[train.silent], R.DAYS)
    rep.table(f"6. Ворота: train, опорные молчат (D = 0, V = 0, L = 0), возражение хотя бы одного из {' '.join(new)}",
              table, "gate")
    rep.text(f"\nКритерий: строк с возражением >= {GATE_MIN_ROWS} (оба дня вместе), доля ошибок среди них >= "
             f"{GATE_MIN_SHARE:.0%}, в каждом дне доля ошибок с возражением выше доли среди всех молчащих.")
    verdict = "ВОРОТА: пройдены" if passed else "ВОРОТА: не пройдены (" + "; ".join(reasons) + ")"
    rep.text(f"\n**{verdict}**")
    total = table.iloc[-1]
    summary.append(("ворота: с возражением / ошибок / доля (train)", "",
                    f"{total['с возражением новых']} / {total['из них ошибок']} / {total['доля ошибок с возражением']}",
                    "пройдены" if passed else "НЕ пройдены"))
    return passed


def section_save(rep, test, base, new):
    template = pd.read_csv(R.DATA / "sample_submission.csv", dtype={"id": str})
    out = template[["id"]].merge(test[["id"]].assign(score=test.s_new.to_numpy()), on="id", validate="one_to_one")
    assert len(out) == N_TEST and out.id.is_unique and set(out.id) == set(template.id), "id test не совпадают с шаблоном"
    assert np.isfinite(out.score).all() and out.score.between(0, 1).all(), "score вне [0, 1] или не конечен"
    path = rep.out / f"test_score{R.members_suffix(base + new)}.csv"
    out.to_csv(path, index=False)
    rep.text(f"\n### 7. Новый score test\n\n`{show(path)}`: {len(out)} уникальных id "
             f"(совпадают с sample_submission), все score конечны, диапазон [{out.score.min():.4f}, {out.score.max():.4f}].")


def main(args):
    R.WORK = ROOT / "outputs" / f"redetect_{args.tag}"
    base, new = list(args.base), list(args.new)
    if set(base) & set(new) or len(set(base + new)) != len(base + new):
        raise SystemExit("участники в --base и --new повторяются")
    lost = missing_preds("train", base) + missing_preds("test", base)
    if lost:
        raise SystemExit("нет предсказаний опорных участников:\n  " + "\n  ".join(map(str, lost)))
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} уже не пустая: выберите новую папку, существующие файлы не перезаписываются")
    out.mkdir(parents=True, exist_ok=True)
    rep = Report(out)
    n_b, n_n = len(base), len(base) + len(new)
    rep.text(f"# Сравнение голосов: {n_b} -> {n_n}\n")
    rep.text(f"Опорные ({n_b}): {' '.join(base)}. Новые ({len(new)}): {' '.join(new) or '-'}. "
             f"Предсказания: {show(R.WORK)}/.")

    skipped = {split: missing_preds(split, new) for split in ("train", "test")}
    for split, lost in skipped.items():
        if lost:
            rep.text(f"\n**{split}: ПРОПУЩЕНО** - нет предсказаний новых участников: "
                     + ", ".join(p.name for p in lost))
    train = None if skipped["train"] else build_table("train", base, new)
    test = None if skipped["test"] else build_table("test", base, new)
    if train is not None:
        rep.text(f"Train: {len(train)} строк; молчащих опорных (D = 0, V = 0, L = 0): {int(train.silent.sum())}.")
    if test is not None:
        rep.text(f"Test: {len(test)} строк; молчащих опорных: {int(test.silent.sum())}.")

    if not section_check(rep, test, train, base, new, args.leader_csv):
        rep.text("\n**Проверка не пройдена: лидер не воспроизводится, дальше не считаю.**")
        rep.save()
        raise SystemExit(1)
    if not new:
        rep.text("\nНовых участников нет: сравнивать не с чем.")
        rep.save()
        return

    summary = [("участников YOLO в D", n_b, n_n, f"+{len(new)}: {' '.join(new)}")]
    if test is not None:
        section_test(rep, test, base, new, summary)
    if train is not None:
        section_train(rep, train, summary)
        section_gate(rep, train, new, summary)
    if test is not None:
        section_save(rep, test, base, new)
    table = pd.DataFrame(summary, columns=["показатель", f"{n_b} голосов", f"{n_n} голосов", "разница / комментарий"])
    rep.table(f"Итог: {n_b} -> {n_n} голосов", table, "summary")
    rep.save()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", nargs="+", default=LEADER_MEMBERS, help="опорные участники (как в redetect.py)")
    parser.add_argument("--new", nargs="*", default=[], help="новые участники, например s3 s3_flip")
    parser.add_argument("--out", required=True, help="новая папка для результатов, например outputs/compare_votes_s3")
    parser.add_argument("--tag", default="strong", help="папка предсказаний outputs/redetect_<tag>")
    parser.add_argument("--leader-csv", default=LEADER_CSV,
                        help="опубликованный CSV лидера: путь или <ревизия>:<путь> в git")
    main(parser.parse_args())
