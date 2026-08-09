import nbd_fitting as nbd
import numpy as np
from pathlib import Path
import uproot

root_folder = Path("../../Data")

file = uproot.open(root_folder / "combined_100k.root")
npart, ncoll, b = nbd.load_glauber_events("glauber_output")

tree = file["urqmd"]
refmult3 = tree.arrays(["mul"], library="np")["mul"] # type: ignore

alpha, mu, k = nbd.fit_nbd(refmult3, npart, ncoll).x

multiplicity = nbd.generate_nbd_multiplicity(npart, ncoll, alpha, mu, k)

np.savez(
    "glauber_output/complete_glauber_output.npz",
    Npart=npart,
    Ncoll=ncoll,
    b=b,
    multiplicity=multiplicity
)