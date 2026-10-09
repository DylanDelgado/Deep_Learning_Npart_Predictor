import pathlib as path
import numpy as np


project_dir = path.Path(__file__).resolve().parents[1]
data_dir = project_dir / 'data'
DEFAULT_SQRT_SNN = 3.9


def load_urqmd(file=None, n_events=None, sqrt_sNN=DEFAULT_SQRT_SNN, include_phi=False, phi_seed=12345,
               include_momentum=False, inelastic_only=True):
    """Load accepted observables, selecting Npart > 0 by default.

    n_events limits ROOT entries read, before selection. Event IDs retain the
    original entry indices. Set inelastic_only=False to reproduce legacy samples.
    sqrt_sNN is the assumed boost energy; legacy ROOT files do not record it.
    """
    import awkward as ak
    import uproot

    if file is None:
        file = data_dir / 'raw/urqmd/combined.root'
    if not np.isfinite(sqrt_sNN) or sqrt_sNN <= 2 * 0.938272:
        raise ValueError('sqrt_sNN must exceed twice the nucleon mass.')

    npart = []
    refmult = []
    protons = []
    features = []
    phi_features = []
    momentum_features = []
    phi_edges = np.linspace(-np.pi, np.pi, 13)
    rng = np.random.default_rng(phi_seed)
    nucleon_mass = 0.938272
    y_cm = np.arccosh(sqrt_sNN / (2 * nucleon_mass))
    eta_edges = np.linspace(0, 2.4, 13)
    pt_edges = np.linspace(0.06, 1.5, 9)

    with uproot.open(file) as source:
        for arrays in source['urqmd'].iterate(
            ['Npart', 'pid', 'px', 'py', 'pz'],
            entry_stop=n_events, step_size='64 MB', library='ak',
        ):
            pid, px, py, pz = (arrays[name] for name in ('pid', 'px', 'py', 'pz'))
            pt = np.sqrt(px**2 + py**2)
            mass = ak.where(abs(pid) == 211, 0.139570,
                            ak.where(abs(pid) == 321, 0.493677, 0.0))
            energy = np.sqrt(pt**2 + pz**2 + mass**2)
            pz_lab = np.cosh(y_cm) * (pz + np.tanh(y_cm) * energy)
            eta_lab = np.arcsinh(pz_lab / ak.where(pt > 0, pt, np.nan))
            ref_cut = (
                ((abs(pid) == 211) | (abs(pid) == 321))
                & (pt > 0.06) & (eta_lab > 0) & (eta_lab < 2.4)
            )
            rapidity = np.arcsinh(pz / np.sqrt(pt**2 + nucleon_mass**2))
            proton_cut = (
                (pid == 2212) & (pt > 0.4) & (pt < 2.0)
                & (rapidity > -0.5) & (rapidity < 0)
            )
            npart.append(ak.to_numpy(arrays['Npart']))
            refmult.append(ak.to_numpy(ak.sum(ref_cut, axis=1)))
            protons.append(ak.to_numpy(ak.sum(proton_cut, axis=1)))

            # A small common input for the MLP and BDT: accepted track counts in eta bins.
            counts = [
                ak.to_numpy(ak.sum(ref_cut & (eta_lab >= lo) & (eta_lab < hi), axis=1))
                for lo, hi in zip(eta_edges[:-1], eta_edges[1:])
            ]
            features.append(np.column_stack(counts))
            if include_momentum:
                # Four-momentum summaries use reference pions and kaons only.
                # The sums retain signed px, py, pz and total energy information.
                momentum_counts = [
                    ak.to_numpy(ak.sum(ref_cut & (pt >= lo) & (pt < hi), axis=1))
                    for lo, hi in zip(pt_edges[:-1], pt_edges[1:])
                ]
                momentum_features.append(np.column_stack([
                    *momentum_counts,
                    ak.to_numpy(ak.sum(ak.where(ref_cut, px, 0), axis=1)),
                    ak.to_numpy(ak.sum(ak.where(ref_cut, py, 0), axis=1)),
                    ak.to_numpy(ak.sum(ak.where(ref_cut, pz, 0), axis=1)),
                    ak.to_numpy(ak.sum(ak.where(ref_cut, energy, 0), axis=1)),
                ]))
            if include_phi:
                # Rotate all tracks in each event together, preserving relative angles.
                # This prevents a fixed simulation reaction-plane direction becoming an input cue.
                rotation = rng.uniform(-np.pi, np.pi, len(pid))
                phi = (np.arctan2(py, px) + rotation[:, None] + np.pi) % (2*np.pi) - np.pi
                counts = [
                    ak.to_numpy(ak.sum(ref_cut & (phi >= lo) & (phi < hi), axis=1))
                    for lo, hi in zip(phi_edges[:-1], phi_edges[1:])
                ]
                phi_features.append(np.column_stack(counts))

    if not npart:
        raise ValueError('No events were loaded.')
    npart = np.concatenate(npart)
    events = dict(
        event_id=np.arange(npart.size), npart=npart,
        refmult=np.concatenate(refmult), protons=np.concatenate(protons),
        features=np.concatenate(features), eta_edges=eta_edges,
        source=str(path.Path(file).resolve()), sqrt_sNN=sqrt_sNN,
    )
    if include_phi:
        events.update(phi_features=np.concatenate(phi_features), phi_edges=phi_edges,
                      phi_seed=phi_seed)
    if include_momentum:
        events.update(momentum_features=np.concatenate(momentum_features),
                      pt_edges=pt_edges)
    events.update(source_mtime=path.Path(file).stat().st_mtime_ns,
                  n_source_events=npart.size, inelastic_only=inelastic_only)
    if inelastic_only:
        selected = npart > 0
        for key in ('event_id', 'npart', 'refmult', 'protons', 'features',
                    'phi_features', 'momentum_features'):
            if key in events:
                events[key] = events[key][selected]
        if not selected.any():
            raise ValueError('No inelastic events (Npart > 0) were loaded.')
    return events


def split_events(n_events, test_fraction=0.2, seed=12345):
    """Use the same train and test events for every model."""
    if n_events < 2 or not 0 < test_fraction < 1:
        raise ValueError('Need at least two events and a test fraction between zero and one.')
    rng = np.random.default_rng(seed)
    index = rng.permutation(n_events)
    n_test = min(n_events - 1, max(1, int(n_events * test_fraction)))
    return np.sort(index[n_test:]), np.sort(index[:n_test])


def save_events(file, **arrays):
    file = path.Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **arrays)


def load_events(file):
    with np.load(file, allow_pickle=False) as events:
        return {name: events[name].copy() for name in events.files}


def require_current_acceptance(events):
    """Reject cached model inputs built with the legacy energy/event selection."""
    if (float(events.get('sqrt_sNN', np.nan)) != DEFAULT_SQRT_SNN or
            not bool(events.get('inelastic_only', False))):
        raise ValueError(f'Regenerate this study\'s cached events and models: '
                         f'current acceptance uses {DEFAULT_SQRT_SNN} GeV and Npart > 0.')
