import pathlib as path
import tempfile
import unittest
import importlib.util
from unittest.mock import patch

import numpy as np
from analysis.data import load_urqmd


@unittest.skipUnless(importlib.util.find_spec('uproot') and importlib.util.find_spec('awkward'),
                     'ROOT reading dependencies unavailable')
class EtaPhiTests(unittest.TestCase):
    def test_legacy_cached_acceptance_is_rejected(self):
        from analysis import data
        with self.assertRaises(ValueError):
            data.require_current_acceptance({'sqrt_sNN': 3.5, 'inelastic_only': True})
        with self.assertRaises(ValueError):
            data.require_current_acceptance({})
        with tempfile.TemporaryDirectory() as directory:
            file = path.Path(directory) / 'current.npz'
            np.savez(file, sqrt_sNN=3.9, inelastic_only=True)
            with np.load(file, allow_pickle=False) as saved:
                data.require_current_acceptance(saved)

    def test_default_energy_and_deepset_cache_use_3_9(self):
        import awkward as ak
        import uproot
        from analysis import data
        from notebooks import deepset_study
        pt, mass = .5, .139570
        mt = np.sqrt(pt**2 + mass**2)
        legacy_boost = np.arccosh(3.5 / (2 * .938272))
        pz = mt * np.sinh(np.arcsinh(pt * np.sinh(2.35) / mt) - legacy_boost)
        with tempfile.TemporaryDirectory() as directory:
            root = path.Path(directory)
            file = root / 'raw/urqmd/combined.root'
            file.parent.mkdir(parents=True)
            with uproot.recreate(file) as output:
                output['urqmd'] = dict(Npart=np.array([10]), pid=ak.Array([[211]]),
                    px=ak.Array([[pt]]), py=ak.Array([[0.0]]), pz=ak.Array([[pz]]))
            current = load_urqmd(file)
            legacy = load_urqmd(file, sqrt_sNN=3.5)
            self.assertEqual(current['sqrt_sNN'], 3.9)
            np.testing.assert_array_equal(current['refmult'], [0])
            np.testing.assert_array_equal(legacy['refmult'], [1])
            with patch.object(data, 'data_dir', root):
                sets, npart, refmult, protons, ids = deepset_study.load_sets(1)
                np.testing.assert_array_equal(refmult, current['refmult'])
                self.assertEqual(sets[0].shape, (0, 7))
                cache = root / 'processed/deepset_events_1_vectorized_v4_snn3.9.npz'
                self.assertTrue(cache.exists())
                with np.load(cache, allow_pickle=False) as saved:
                    self.assertEqual(float(saved['sqrt_sNN']), 3.9)
                np.testing.assert_array_equal(deepset_study.load_sets(1)[2], refmult)

    def test_protons_do_not_enter_either_histogram(self):
        import awkward as ak
        import uproot

        with tempfile.TemporaryDirectory() as directory:
            files = [path.Path(directory)/'mesons.root', path.Path(directory)/'with_protons.root']
            for file, baryons in zip(files, [False, True]):
                pid = [[211, -211, 321, -321], [211], []]
                px = [[.5, -.5, 0., 0.], [.5], []]
                py = [[0., 0., .5, -.5], [0.], []]
                pz = [[-.1]*4, [-.1], []]
                if baryons:
                    for event in range(3):
                        pid[event] += [2212, -2212]
                        px[event] += [.5, -.5]
                        py[event] += [0., 0.]
                        pz[event] += [-.1, -.1]
                with uproot.recreate(file) as output:
                    output['urqmd'] = dict(Npart=np.array([20,10,2]), pid=ak.Array(pid),
                                           px=ak.Array(px), py=ak.Array(py), pz=ak.Array(pz))
            a, b = [load_urqmd(file, include_phi=True, include_momentum=True) for file in files]
            for name in ['refmult','features','phi_features','momentum_features']:
                np.testing.assert_array_equal(a[name], b[name])
            np.testing.assert_array_equal(b['refmult'], [4,1,0])
            np.testing.assert_array_equal(b['features'].sum(axis=1), b['refmult'])
            np.testing.assert_array_equal(b['phi_features'].sum(axis=1), b['refmult'])
            np.testing.assert_array_equal(b['protons'], a['protons']+1)
            repeat = load_urqmd(files[1], include_phi=True)
            np.testing.assert_array_equal(repeat['phi_features'], b['phi_features'])

    def test_inelastic_selection_preserves_root_event_ids(self):
        import awkward as ak
        import uproot
        with tempfile.TemporaryDirectory() as directory:
            file = path.Path(directory) / 'events.root'
            with uproot.recreate(file) as output:
                output['urqmd'] = dict(Npart=np.array([0, 10, 0, 20]),
                    pid=ak.Array([[211]] * 4), px=ak.Array([[.5]] * 4),
                    py=ak.Array([[0.0]] * 4), pz=ak.Array([[-.1]] * 4))
            selected = load_urqmd(file)
            np.testing.assert_array_equal(selected['event_id'], [1, 3])
            np.testing.assert_array_equal(selected['npart'], [10, 20])
            self.assertEqual(selected['n_source_events'], 4)
            legacy = load_urqmd(file, inelastic_only=False)
            np.testing.assert_array_equal(legacy['event_id'], np.arange(4))
