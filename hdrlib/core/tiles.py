"""Matrices drawn as images for the hand-written TikZ figures of the dissertation."""
from pathlib import Path

import numpy as np

POSITIVE, NEGATIVE = np.array([0xB3, 0x26, 0x1E]), np.array([0x1D, 0x4E, 0x9E])


def save_tile(matrix, path, cell: int = 24, root: bool = True) -> None:
    """One flat square per coefficient: white at 0, red if positive, blue if negative.

    The colour scale is the matrix's own largest absolute value. With ``root``,
    intensities follow the square root of the coefficients, which keeps small
    ones legible.
    """
    from PIL import Image

    t = matrix / np.abs(matrix).max()
    if root:
        t = np.sign(t) * np.sqrt(np.abs(t))
    a = np.abs(t)[..., None]
    rgb = 255 * (1 - a) + np.where(t[..., None] > 0, POSITIVE, NEGATIVE) * a
    rgb = np.kron(rgb.round().astype(np.uint8), np.ones((cell, cell, 1), np.uint8))
    Image.fromarray(rgb).save(Path(path), optimize=True)
