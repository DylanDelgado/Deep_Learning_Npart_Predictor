import pathlib as path
import tempfile
import unittest
import importlib.util

import numpy as np
from analysis.data import load_urqmd


@unittest.skipUnless(importlib.util.find_spec('uproot') and importlib.util.find_spec('awkward'),
                     'ROOT reading dependencies unavailable')
class EtaPhiTests(unittest.TestCase):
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
            a, b = [load_urqmd(file, include_phi=True) for file in files]
            for name in ['refmult','features','phi_features']:
                np.testing.assert_array_equal(a[name], b[name])
            np.testing.assert_array_equal(b['refmult'], [4,1,0])
            np.testing.assert_array_equal(b['features'].sum(axis=1), b['refmult'])
            np.testing.assert_array_equal(b['phi_features'].sum(axis=1), b['refmult'])
            np.testing.assert_array_equal(b['protons'], a['protons']+1)
            repeat = load_urqmd(files[1], include_phi=True)
            np.testing.assert_array_equal(repeat['phi_features'], b['phi_features'])
