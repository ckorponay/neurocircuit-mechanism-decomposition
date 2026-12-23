import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from neurocircuit.atlas.cbgtc_v1 import canonical_rois, build_routing_mask
from neurocircuit.receiver import StriatalReceiver, receiver_factors, cross_session_error
from neurocircuit.scripts.assemble_hcpya_pilot import assemble
from neurocircuit.scripts.hcpya_manifest import RUNS, write_tsv, read_manifest
from neurocircuit.scripts.hcpya_tom_manifest import SOURCE


class ReceiverTests(unittest.TestCase):
    def setUp(self):
        self.rois = canonical_rois()
        self.mask = build_routing_mask()
        self.base = np.random.default_rng(7).uniform(.01, .1, self.mask.shape)
        self.model = StriatalReceiver(self.rois, self.mask, self.base[self.mask])
        self.ref = self.model.reference
        self.fam = self.model.families

    def fit(self, scale):
        return receiver_factors(self.ref, self.ref*scale, self.fam)

    def test_receiver_and_transfer(self):
        g = np.ones(20)
        g[7] = .6
        a = self.model.fit((self.base * self.model.multipliers(np.log(g)))[self.mask])
        np.testing.assert_allclose(np.exp(a["receiver_log_gain"]), g)
        np.testing.assert_allclose(a["pathway_log_residual"], 0., atol=1e-12)
        self.assertEqual(len(cross_session_error(a, a)), 4)
        for row in cross_session_error(a, a):
            self.assertLess(row["receiver_mae"], 1e-12)
            self.assertGreater(row["neutral_mae"], .01)

    def test_edge_source_and_reconstruction(self):
        scale = np.ones_like(self.ref)
        scale[0] *= .45
        scale[4, 3] *= .3
        scale[:, 6] *= .7
        a = self.fit(scale)
        self.assertAlmostEqual(a["source_log_scale"][0], np.log(.45))
        self.assertAlmostEqual(a["pathway_log_residual"][4, 3], np.log(.3))
        self.assertAlmostEqual(a["receiver_log_gain"][3], 0.)
        self.assertAlmostEqual(a["receiver_log_gain"][6], np.log(.7))
        np.testing.assert_allclose(np.exp(a["source_log_scale"][:, None] +
            a["receiver_log_gain"] + a["pathway_log_residual"]), scale)

    def test_shared_cortical_effect_and_missing_support(self):
        scale = np.ones_like(self.ref)
        scale[self.fam == "C", 1] *= .4
        a = self.fit(scale)
        self.assertAlmostEqual(a["receiver_log_gain"][1], 0.)
        self.assertAlmostEqual(a["family_log_median"][0, 1], np.log(.4))
        scale[self.fam != "C", 1] = 0.
        a = self.fit(scale)
        self.assertTrue(np.isnan(a["receiver_log_gain"][1]))
        np.testing.assert_allclose(self.model.multipliers(a["receiver_log_gain"]), 1.)
        with self.assertRaises(ValueError):
            self.fit(-1)

    def test_holdout_excludes_family_and_global_scale(self):
        scale = np.ones_like(self.ref)
        scale[self.fam != "C", 1] *= .7
        a = self.fit(scale)
        scale[self.fam == "C", 1] *= 2
        b = self.fit(scale)
        np.testing.assert_allclose(a["leave_family_out"][0], b["leave_family_out"][0])
        np.testing.assert_allclose(self.fit(.6)["receiver_log_gain"], 0., atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_receiver_only_forward(self):
        import torch
        from neurocircuit.scripts.benchmark_empirical import atlas_spec, make_model
        from neurocircuit.scripts.benchmark_hcpya_repeat import receiver_model
        route, dyn = map(torch.tensor, atlas_spec("cbgtc_v1")[1])
        group = make_model("persistent", 0, 164)
        group.initialize_routing_(route)
        gain = np.zeros(20)
        gain[0] = np.log(.6)
        before = group.transformer.persistent.coefficients.detach().clone()
        modified = receiver_model(group, self.model, gain, route, dyn, .72, .98)
        expected = before.clone()
        expected[self.model.sources, self.model.targets[0], :] *= .6
        torch.testing.assert_close(modified.transformer.persistent.coefficients, expected)
        torch.testing.assert_close(group.transformer.persistent.coefficients, before)
        torch.testing.assert_close(modified.ssm.continuous_matrices(dyn)[0],
                                   group.ssm.continuous_matrices(dyn)[0])


class PilotTests(unittest.TestCase):
    def test_24_subject_order_and_guards(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = list(range(100000, 100024))
            reserves = [500000, 400000, 600000, 700000, 800000, 300000]
            missing = [i for j in [0, 64, 72, 80] for i in range(j,j+4)]
            for name, ids, absent in [("first",old,missing),("extra",reserves,range(12,16))]:
                rows = []
                for sid in ids:
                    for run in RUNS:
                        rows.append(dict(subject_id=sid, run_id=run, status="eligible",
                                         cleaned_source=SOURCE, span_start=20, span_stop=1200))
                        if len(rows)-1 in absent:
                            continue
                        dest = root/f"{sid}_{run}"
                        (dest/"clean/rshrf").mkdir(parents=True)
                        (dest/"clean.npz").write_bytes(b"a")
                        (dest/"clean/rshrf/hrf.npz").write_bytes(b"b")
                        (dest/"qc.json").write_text(json.dumps(dict(
                            minimum_coverage=.81, low_event_rois=0, motion_censoring=True,
                            atlas_sha256="test", cleaned_source=SOURCE, window_start=20,
                            window_stop=1200)))
                write_tsv(root/name,rows)
            args = (root/"first",root/"extra",root,root/"final")
            with self.assertRaises(ValueError):
                assemble(*args,expected_primary=missing,expected_reserve=[])
            expected = dict(expected_primary=missing,expected_reserve=range(12,16))
            self.assertEqual(assemble(*args,**expected)["runs"],96)
            got = read_manifest(root/"final")
            self.assertEqual([int(r["subject_id"]) for r in got[-16::4]],
                             [500000, 400000, 600000, 800000])
            with self.assertRaises(FileExistsError):
                assemble(*args,**expected)


if __name__ == "__main__":
    unittest.main()
