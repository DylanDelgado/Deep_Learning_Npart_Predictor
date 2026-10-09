"""Small helpers shared by analysis figures."""

from pathlib import Path

import matplotlib.pyplot as plt


def save_figure(fig, output_dir, name, *, formats=("png", "pdf"), dpi=180,
                close=True):
    """Save a figure in each requested format under ``output_dir/<format>``."""
    output_dir = Path(output_dir)
    fig.tight_layout()
    paths = []
    for image_format in formats:
        folder = output_dir / image_format
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.{image_format}"
        fig.savefig(path, dpi=dpi)
        paths.append(path)
    if close:
        plt.close(fig)
    return paths
