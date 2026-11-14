"""Checks for compare_votes: votes matrix, the leader formula with more members, pairs, ties, queue and gate."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import compare_votes as C

DAYS = ["20261025", "20261026"]


class FormulaTest(unittest.TestCase):
    def test_hall_person_gets_pose_in_denominator(self):
        # человек в зале: D' = (votes + P) / (n + 1); 8 участников, 2 голоса против, поза против
        s = C.leader_score([0.8], [2], 8, [1], [0], [0], [True])
        self.assertAlmostEqual(float(s[0]), (0.2 + 3 / 9) / 4)

    def test_other_rows_use_plain_share(self):
        s = C.leader_score([0.8, 0.8], [2, 2], 8, [1, 1], [0, 1], [0, 0], [False, False])
        np.testing.assert_allclose(s, [(0.2 + 2 / 8) / 4, (0.2 + 2 / 8 + 2) / 4])

    def test_new_members_that_agree_only_rescale(self):
        # новые участники нашли пару: голосов столько же, n растёт - D падает с 1/6 до 1/8
        old = C.leader_score([0.5], [1], 6, [0], [0], [0], [False])
        new = C.leader_score([0.5], [1], 8, [0], [0], [0], [False])
        self.assertAlmostEqual(float(old[0] - new[0]), (1 / 6 - 1 / 8) / 4)


class VotesMatrixTest(unittest.TestCase):
    def test_reindexes_by_id_and_flips_matched(self):
        frames = [pd.DataFrame({"id": ["b", "a"], "matched": [True, False]})]
        np.testing.assert_array_equal(C.votes_matrix(pd.Series(["a", "b"]), frames), [[1.0, 0.0]])

    def test_missing_rows_raise(self):
        with self.assertRaises(ValueError):
            C.votes_matrix(pd.Series(["a", "c"]), [pd.DataFrame({"id": ["a"], "matched": [True]})])

    def test_no_members_gives_empty_matrix(self):
        self.assertEqual(C.votes_matrix(pd.Series(["a", "b"]), []).shape, (0, 2))


class PairsAndRanksTest(unittest.TestCase):
    def test_fixed_and_broken_pairs(self):
        error = [1, 1, 0, 0]
        old = [0.1, 0.9, 0.5, 0.5]   # ошибка 0.1 ниже обоих верных, 0.9 выше обоих
        new = [0.6, 0.9, 0.5, 0.95]  # первая ошибка поднялась над одним верным; верный 0.95 обогнал обе
        fixed, broken, total, before, after = C.pair_changes(error, old, new)
        self.assertEqual((total, before, after), (4, 2, 2))
        self.assertEqual((fixed, broken), (1, 1))

    def test_tie_counts_as_half_step(self):
        fixed, broken, *_ = C.pair_changes([1, 0], [0.4, 0.5], [0.5, 0.5])
        self.assertEqual((fixed, broken), (1, 0))

    def test_queue_rank_top_is_one(self):
        np.testing.assert_array_equal(C.queue_rank([0.1, 0.9, 0.5]), [3, 1, 2])

    def test_tied_rows(self):
        self.assertEqual(C.tied_rows([0.1, 0.2, 0.2, 0.3, 0.3, 0.3]), 5)


def silent_rows(day, objected_errors, objected_ok, quiet_errors, quiet_ok):
    parts = [(1, 1)] * objected_errors + [(1, 0)] * objected_ok + [(0, 1)] * quiet_errors + [(0, 0)] * quiet_ok
    return pd.DataFrame([{"day": day, "objected": bool(o), "error": e} for o, e in parts])


class GateTest(unittest.TestCase):
    def test_passes(self):
        df = pd.concat([silent_rows(DAYS[0], 3, 2, 1, 14), silent_rows(DAYS[1], 3, 2, 1, 24)])
        table, passed, reasons = C.gate(df, DAYS)
        self.assertTrue(passed, reasons)
        self.assertEqual(table.iloc[-1]["с возражением новых"], 10)

    def test_too_few_rows(self):
        df = pd.concat([silent_rows(DAYS[0], 2, 1, 0, 10), silent_rows(DAYS[1], 2, 1, 0, 10)])
        _, passed, reasons = C.gate(df, DAYS)
        self.assertFalse(passed)
        self.assertIn("< 8", reasons[0])

    def test_low_share(self):
        df = pd.concat([silent_rows(DAYS[0], 1, 4, 0, 10), silent_rows(DAYS[1], 1, 4, 0, 10)])
        _, passed, _ = C.gate(df, DAYS)
        self.assertFalse(passed)

    def test_sign_must_hold_each_day(self):
        # день 1: ошибки только среди молчащих без возражения - разница с базой отрицательна
        df = pd.concat([silent_rows(DAYS[0], 8, 2, 0, 10), silent_rows(DAYS[1], 0, 2, 2, 0)])
        _, passed, reasons = C.gate(df, DAYS)
        self.assertFalse(passed)
        self.assertTrue(any("оба дня" in r for r in reasons))

    def test_day_without_objections_fails(self):
        df = pd.concat([silent_rows(DAYS[0], 8, 2, 0, 10), silent_rows(DAYS[1], 0, 0, 1, 9)])
        _, passed, _ = C.gate(df, DAYS)
        self.assertFalse(passed)


if __name__ == "__main__":
    unittest.main()
