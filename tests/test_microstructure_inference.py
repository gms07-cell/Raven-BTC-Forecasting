"""Synthetic D040 correction checks; no real data accessed."""
import unittest
import numpy as np
import pyarrow as pa
import microstructure_inference as s
import microstructure_research as e
import research as r


def rows(pred, ts=None, folds=None):
    n = len(pred)
    return pa.table(dict(ts_local=np.arange(n)*r.SECOND if ts is None else ts,
                         fold=np.ones(n,int) if folds is None else folds,
                         actual_bp=np.ones(n), prediction_bp=pred, tail=np.zeros(n,bool)))


class InferenceTests(unittest.TestCase):
    def test_original_two_thousand_draws_are_exactly_preserved(self):
        rng = np.random.default_rng(4)
        a, b = rows(rng.normal(size=1000)), rows(rng.normal(size=1000))
        draws, observed, blocks = s.block_draws(a,b)
        self.assertEqual(s.describe(draws[:2000],observed,blocks), e.cluster_uncertainty(a,b))

    def test_resolution_can_pass_108_comparisons_for_unambiguous_gain(self):
        a,b = rows(np.ones(1000)),rows(np.zeros(1000))
        draws, observed, blocks = s.block_draws(a,b)
        old=s.describe(draws[:2000],observed,blocks)
        new=s.describe(draws,observed,blocks)
        self.assertGreater(old['approximate_one_sided_p']*108,.05)
        result=s.adjust([dict(new) for _ in range(108)])
        self.assertLess(result[0]['holm_p_within_E008'],.05)
        self.assertAlmostEqual(result[0]['holm_p_within_E008'],108/10001)

    def test_no_gain_is_not_significant(self):
        a=rows(np.zeros(1000));draws,observed,blocks=s.block_draws(a,a)
        self.assertEqual(s.describe(draws,observed,blocks)['approximate_one_sided_p'],1.)

    def test_blocks_split_at_gap_fold_and_five_minute_boundary(self):
        ts=np.array([299,300,301,303,304,305])*r.SECOND
        a=rows(np.ones(6),ts,np.array([1,1,1,1,2,2]))
        _,_,blocks=s.block_draws(a,a,100)
        self.assertEqual(blocks,4)

    def test_misaligned_or_invalid_predictions_are_rejected(self):
        a=rows(np.ones(3));b=rows(np.ones(3),np.array([0,1,3])*r.SECOND)
        with self.assertRaises(ValueError):s.block_draws(a,b)
        a=rows([0.,np.nan,0.])
        with self.assertRaises(ValueError):s.block_draws(a,a)
        a=rows(np.ones(3),np.array([1,1,2])*r.SECOND)
        with self.assertRaises(ValueError):s.block_draws(a,a)

    def test_changed_contrast_set_is_rejected_before_scoring(self):
        with self.assertRaises(ValueError):s.supplement(None,dict(contrasts=[]))
        self.assertEqual(len(s.registered_keys()),108)


if __name__=='__main__':unittest.main()
