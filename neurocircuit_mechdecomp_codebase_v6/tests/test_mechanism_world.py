"""The generator is independently executable without PyTorch."""
import unittest
import numpy as np
from neurocircuit.synthetic.mechanism_world import (
    generate, known_A_oracle, SOURCE, TARGET, OTHER_SOURCE,
)


class TestMechanismWorld(unittest.TestCase):
    def test_exact_ambiguity_and_observation_only_manipulation(self):
        for tr in (1., 2.):
            a = generate(seed=19, runs=3, frames=64, tr=tr)
            b = generate("scale_alias", seed=19, runs=3, frames=64, tr=tr)
            np.testing.assert_array_equal(a.x, b.x)
            np.testing.assert_array_equal(a.y, b.y)
            np.testing.assert_array_equal(a.effective, b.effective)
            self.assertEqual(b.receptivity[TARGET], 2 * a.receptivity[TARGET])
            self.assertEqual(b.efficacy[SOURCE, TARGET], .5 * a.efficacy[SOURCE, TARGET])
            v = generate("vascular", seed=19, runs=3, frames=64, tr=tr)
            np.testing.assert_array_equal(a.x, v.x)
            self.assertGreater(np.max(abs(a.y-v.y)), .05)
            n = generate("null", seed=19, runs=3, frames=64, tr=tr)
            np.testing.assert_array_equal(n.y, a.y)

    def test_separate_mechanisms_and_mask_convention(self):
        a, b, c, d, e, f = [generate(s, runs=2, frames=64)
                  for s in ("baseline", "source", "pathway", "receiver", "lag", "recurrent")]
        np.testing.assert_array_equal(a.effective, b.effective)
        np.testing.assert_allclose(b.x[:, SOURCE], a.x[:, SOURCE]*.5)
        self.assertFalse(np.array_equal(a.x, b.x))
        self.assertAlmostEqual(c.effective[SOURCE,TARGET].sum(),
                               .4*a.effective[SOURCE,TARGET].sum())
        np.testing.assert_array_equal(c.effective[OTHER_SOURCE,TARGET], a.effective[OTHER_SOURCE,TARGET])
        np.testing.assert_allclose(d.effective[:,TARGET], .4*a.effective[:,TARGET])
        np.testing.assert_allclose(e.effective.sum(-1), a.effective.sum(-1))
        self.assertEqual(e.lag_seconds[e.effective[SOURCE,TARGET].argmax()], 6.)
        self.assertGreater(f.A_c[5,4], a.A_c[5,4])
        self.assertTrue(a.dynamics_mask[4,5])
        self.assertTrue(np.all(np.linalg.eigvals(a.A_c).real < 0))
        self.assertFalse(a.effective[~a.route_mask].any())
        np.testing.assert_allclose(a.routing.sum((0,2)), a.route_mask.any(0))

    def test_privileged_oracle_recovers_noise_free_receiver_coefficients(self):
        w = generate(seed=18, runs=4, frames=128, process_noise=0.)
        np.testing.assert_allclose(known_A_oracle(w, 3), w.effective, atol=1e-10)

    def test_independent_runs_and_repeatability(self):
        a = generate(seed=2, runs=3, frames=64)
        b = generate(seed=2, runs=3, frames=64)
        np.testing.assert_array_equal(a.x, b.x)
        self.assertFalse(np.array_equal(a.x[0], a.x[1]))


if __name__ == "__main__":
    unittest.main()
