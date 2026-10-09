import nbd_fitting as nbd
import numpy as np
import pathlib as path
import uproot

project_dir = path.Path(__file__).resolve().parents[2]
output_dir = project_dir / 'data/raw/glauber'
root_file = project_dir / 'data/raw/urqmd/combined.root'

npart, ncoll, b = nbd.load_glauber_events(output_dir)
with uproot.open(root_file) as file:
    refmult3 = file['urqmd']['mul'].array(library='np')

fit = nbd.fit_nbd(refmult3, npart, ncoll)
if not fit.success:
    raise RuntimeError(f'NBD fit failed: {fit.message}')
alpha, mu, k = fit.x
multiplicity = nbd.generate_nbd_multiplicity(npart, ncoll, alpha, mu, k)

np.savez(
    output_dir / 'complete_glauber_output.npz',
    Npart=npart, Ncoll=ncoll, b=b, multiplicity=multiplicity,
    alpha=alpha, mu=mu, k=k, seed=12345, fit_loss=fit.fun,
)
