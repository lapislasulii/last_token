"""Общие функции разбора лидера: собрать таблицы сигналов лидера на отложенных днях train и на test."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import redetect as R  # noqa: E402
import person_vote as PV  # noqa: E402

R.WORK = ROOT / "outputs" / "redetect_strong"
MEMBERS = ["base", "s1", "s2", "base_flip", "s1_flip", "s2_flip"]
LEADER_SUB = ROOT / "submissions" / "redetect_strong_ens-base-s1-s2-base_flip-s1_flip-s2_flip_pvote_nowin_legs_veto.csv"


def train_table():
    train = R.load("train.csv", dtype={"id": str})
    train = train[train.class_name != "table"].copy()
    train["day"] = train.frame_id.map(R.frame_day("train"))
    frames = [R.oof_features(train, m) for m in MEMBERS]
    df = PV.add_signals(train, "train", frames)
    _, df["score"] = PV.scores(df, True, True)
    for m, f in zip(MEMBERS, frames):
        f = f.set_index("id").reindex(df.id)
        df[f"m_{m}"] = f.matched.to_numpy()
        df[f"iou_{m}"] = f.iou_same.to_numpy()
        df[f"mc_{m}"] = f.match_conf.to_numpy()
    return df


def test_table():
    test = R.load("test.csv", dtype={"id": str})
    frames = [test.merge(R.agreement_features(test, pd.read_csv(R.pred_path("all", m))), on="id") for m in MEMBERS]
    df = PV.add_signals(test, "test", frames)
    _, df["score"] = PV.scores(df, True, True)
    for m, f in zip(MEMBERS, frames):
        f = f.set_index("id").reindex(df.id)
        df[f"m_{m}"] = f.matched.to_numpy()
        df[f"iou_{m}"] = f.iou_same.to_numpy()
        df[f"mc_{m}"] = f.match_conf.to_numpy()
    return df
