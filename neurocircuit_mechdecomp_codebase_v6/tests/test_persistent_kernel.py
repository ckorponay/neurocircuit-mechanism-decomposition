"""Independent positive-routing tests; no torch needed."""
import unittest
import numpy as np
from neurocircuit.synthetic.mechanism_world import generate, SOURCE, TARGET, OTHER_SOURCE
from neurocircuit.synthetic.persistent_kernel import (
    fit_positive_known_A, factor_effective_kernel, static_prediction,
)


class TestPersistentKernel(unittest.TestCase):
    def test_recovers_shift_without_receiving_true_lag(self):
        for scenario, true_lag in (("baseline",2.), ("lag",6.)):
            w=generate(scenario,seed=0,runs=6,frames=192,tr=1.)
            C=fit_positive_known_A(w,4)
            gain,q=factor_effective_kernel(C)
            np.testing.assert_allclose(C,q*gain[None,:,None],atol=1e-12)
            self.assertTrue((C>=0).all())
            self.assertFalse(C[~w.route_mask].any())
            self.assertLess(abs(np.dot(q[SOURCE,TARGET],w.lag_seconds)/q[SOURCE,TARGET].sum()-true_lag),.25)
            self.assertLess(np.sqrt(np.mean((C[w.route_mask]-w.effective[w.route_mask])**2)),.015)

    def test_noise_free_receiver_recovery_and_scenario_selectivity(self):
        a,p,r=[generate(s,seed=3,runs=4,frames=128,process_noise=0.)
               for s in ("baseline","pathway","receiver")]
        C=[fit_positive_known_A(w,3) for w in (a,p,r)]
        for w,c in zip((a,p,r),C):
            np.testing.assert_allclose(c,w.effective,atol=1e-8)
            burn=w.hrf.shape[1]-1
            pred=static_prediction(w,c,w.A_c,w.x[3:],burn)
            np.testing.assert_allclose(pred[:,4:,:],w.x[3:,4:,burn+1:],atol=1e-8)
        self.assertAlmostEqual(C[0][OTHER_SOURCE,TARGET].sum(),C[1][OTHER_SOURCE,TARGET].sum())
        self.assertLess(C[2][OTHER_SOURCE,TARGET].sum(),C[0][OTHER_SOURCE,TARGET].sum())
        self.assertAlmostEqual(C[1][SOURCE,TARGET].sum(),C[2][SOURCE,TARGET].sum())

    def test_rank_and_gain_factorization(self):
        w=generate(runs=3,frames=64)
        g,q=factor_effective_kernel(w.effective)
        np.testing.assert_allclose(q.sum((0,2)),w.route_mask.any(0))
        np.testing.assert_allclose(g,np.diag(w.B_c))


if __name__=="__main__":
    unittest.main()
