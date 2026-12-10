# Hyperspectral scenes: download, read, and the pre-processing pipeline.
#
# The scenes are the classic AVIRIS/ROSIS ones distributed by the GIC of the
# Universidad del País Vasco. Each comes as two .mat files — the cube and its
# ground truth — plus, for some, a "corrected" cube with the water-absorption
# bands removed. The corrected version is the one to use: the removed bands
# carry no signal and would only inflate the dimension.
#
# The pipeline is the one every covariance-based segmentation uses:
#
#   image -> remove the global mean -> PCA to n_features bands
#         -> sliding window -> one covariance per pixel
#
# and it is where the dimensional regime that motivates the whole comparison
# becomes concrete: a 5x5 window gives 25 samples for 5 to 16 bands, so the
# concentration ratio c = d/N sits between 0.2 and 0.64. Nowhere near the
# classical asymptotic regime, where c would tend to 0.

from pathlib import Path
from typing import Tuple, Union
from urllib.request import urlretrieve

import numpy as np

from ..core.xp import array_namespace, batched_eigh, unfold2d


__all__ = [
    "SCENES",
    "download_scene",
    "read_scene",
    "remove_global_mean",
    "pca_image",
    "sliding_window_vectorize",
    "unvectorize_labels",
    "covariance_per_pixel",
    "read_split",
    "prepare_scene",
]


# Each entry: the files to fetch, the key of the cube inside its .mat, the key
# of the ground truth, and the number of classes excluding the undefined one.
SCENES = {
    "indianpines": {
        # Served by the RSLab mirror at Tehran; the historical GIC pages at
        # www.ehu.eus host the same files but are not always reachable.
        "urls": {
            "Indian_pines_corrected.mat":
                "https://rslab.ut.ac.ir/documents/437291/1493606/Indian_pines_corrected.mat/"
                "cb74f75f-a162-9a6a-9c2f-e2980f244a4c?t=1710109885237&download=true",
            "Indian_pines_gt.mat":
                "https://rslab.ut.ac.ir/documents/437291/1493606/Indian_pines_gt.mat/"
                "d4d7756f-c9fe-bb6b-5ca9-759bfab3404a?t=1710110013281&download=true",
            "Indian_pines.mat":
                "https://rslab.ut.ac.ir/documents/437291/1493606/Indian_pines.mat/"
                "865099e1-7483-e1d7-4688-166a42d28575?t=1710110076491&download=true",
        },
        "cube": ("Indian_pines_corrected.mat", "indian_pines_corrected"),
        "cube_raw": ("Indian_pines.mat", "indian_pines"),
        "labels": ("Indian_pines_gt.mat", "indian_pines_gt"),
        "n_classes": 16,
    },
    "salinas": {
        "urls": {
            "Salinas_corrected.mat":
                "https://zenodo.org/records/15771735/files/Salinas_corrected.mat?download=1",
            "Salinas_gt.mat":
                "https://zenodo.org/records/15771735/files/Salinas_gt.mat?download=1",
            "Salinas.mat":
                "https://zenodo.org/records/15771735/files/Salinas.mat?download=1",
        },
        "cube": ("Salinas_corrected.mat", "salinas_corrected"),
        "cube_raw": ("Salinas.mat", "salinas"),
        "labels": ("Salinas_gt.mat", "salinas_gt"),
        "n_classes": 16,
    },
}

# WHU-Hi (Wuhan University, RSIDEA; Zhong et al., Remote Sens. Environ. 2020):
# three UAV scenes at 0.04-0.46 m, 270-274 bands, with ground truth on most of
# the image, which is what makes them more reliable than Indian Pines for
# scoring a segmentation. The data are shared on request and may not be
# redistributed, so there is no URL: unzip the "Tiff_format" archive into
# <data_path>/whuhi/. The TIFFs are band-first, (bands, rows, columns).
_WHUHI = "whuhi/Tiff_format/WHU-Hi-{0}/WHU-Hi-{0}"
for _key, _name, _n in (("longkou", "LongKou", 9), ("hanchuan", "HanChuan", 16),
                        ("honghu", "HongHu", 22)):
    SCENES[f"whuhi-{_key}"] = {
        "urls": {},
        "format": "tiff",
        "cube": (_WHUHI.format(_name) + ".tif", None),
        "labels": (_WHUHI.format(_name) + "_gt.tif", None),
        # Official per-class training/test masks, Train{n}.tif / Test{n}.tif.
        "splits": "whuhi/Tiff_format/WHU-Hi-{0}/Training samples and test samples".format(_name),
        "n_classes": _n,
    }


def download_scene(name: str, data_path: Union[str, Path], raw: bool = False) -> Path:
    """Fetch a scene's ``.mat`` files if they are not there already.

    Parameters
    ----------
    name : str
        Key of :data:`SCENES`.
    data_path : str or Path
        Destination directory; created if missing.
    raw : bool, optional
        Also fetch the uncorrected cube. Off by default — it is only useful to
        show what the water-absorption bands look like.

    Returns
    -------
    Path
        The directory the files live in.
    """
    if name not in SCENES:
        raise KeyError(f"Unknown scene {name!r}; known: {sorted(SCENES)}")
    scene = SCENES[name]
    data_path = Path(data_path).expanduser()
    data_path.mkdir(parents=True, exist_ok=True)
    if scene.get("format") == "tiff":
        missing = [f for f, _ in (scene["cube"], scene["labels"])
                   if not (data_path / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"{name} is not downloadable (shared on request, no "
                f"redistribution). Unzip the WHU-Hi Tiff_format archive into "
                f"{data_path / 'whuhi'}; missing: {missing}")
        return data_path

    wanted = {scene["cube"][0], scene["labels"][0]}
    if raw:
        wanted.add(scene["cube_raw"][0])

    for filename, url in scene["urls"].items():
        if filename not in wanted:
            continue
        destination = data_path / filename
        if destination.exists():
            continue
        print(f"Downloading {filename} -> {destination}")
        urlretrieve(url, destination)
        # Some mirrors sit behind a challenge page that answers 200 with HTML.
        # Left alone, the result is a file named .mat that scipy rejects much
        # later with an unhelpful message, so check it here.
        with open(destination, "rb") as handle:
            head = handle.read(4)
        if not head.startswith(b"MATL") and head[:2] != b"\x50\x4b":
            destination.unlink()
            raise RuntimeError(
                f"{url}\ndid not return a MATLAB file — the mirror probably "
                f"served a challenge or error page. Download {filename} by "
                f"hand into {data_path} and run again."
            )
    return data_path


def read_scene(
    name: str, data_path: Union[str, Path], corrected: bool = True
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Read a scene as ``(cube, labels, n_classes)``.

    The cube is ``(n_rows, n_columns, n_bands)`` in float64 and the labels are
    ``(n_rows, n_columns)`` integers, with ``0`` marking the undefined zones.
    Those zones are kept in the cube — they still contribute samples to their
    neighbours' windows — but are excluded from every score, since their
    ground truth is not reliable.
    """
    from scipy.io import loadmat  # local: scipy is only needed to read .mat

    scene = SCENES[name]
    data_path = Path(data_path).expanduser()
    if scene.get("format") == "tiff":
        import tifffile  # local: only the WHU-Hi scenes need it
        cube = tifffile.imread(data_path / scene["cube"][0])
        cube = np.ascontiguousarray(np.moveaxis(cube, 0, -1), dtype=np.float64)
        labels = tifffile.imread(data_path / scene["labels"][0]).astype(np.int64)
        return cube, labels, scene["n_classes"]
    cube_file, cube_key = scene["cube"] if corrected else scene["cube_raw"]
    labels_file, labels_key = scene["labels"]

    cube = loadmat(data_path / cube_file)[cube_key].astype(np.float64)
    labels = loadmat(data_path / labels_file)[labels_key].astype(np.int64)
    return cube, labels, scene["n_classes"]


def read_split(
    name: str, data_path: Union[str, Path], n_train: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Read an official training/test split as ``(train, test)`` label maps.

    Only the WHU-Hi scenes have one. ``Train{n}.tif`` holds ``n`` pixels per
    class and ``Test{n}.tif`` every other labelled pixel. Both are class maps,
    not binary masks: a pixel carries its class number, numbered as in the
    ``_gt`` file, and 0 elsewhere. On the three scenes, for every ``n``, the
    two maps are disjoint, agree with the ground truth wherever they are
    non-zero, and together cover exactly its labelled pixels.

    Returns two ``(n_rows, n_columns)`` int64 arrays.
    """
    scene = SCENES[name]
    if "splits" not in scene:
        raise KeyError(f"{name} has no official training/test split")
    import tifffile  # local: only the WHU-Hi scenes need it

    folder = Path(data_path).expanduser() / scene["splits"]
    train = tifffile.imread(folder / f"Train{n_train}.tif").astype(np.int64)
    test = tifffile.imread(folder / f"Test{n_train}.tif").astype(np.int64)
    return train, test


def remove_global_mean(cube):
    """Subtract the mean spectrum of the whole image.

    Done before the PCA and before the windowing: the covariances that follow
    are covariances of the *deviation* from the scene's average spectrum, which
    is what makes them comparable from one pixel to another.
    """
    xp = array_namespace(cube)
    return cube - xp.mean(cube, axis=(0, 1), keepdims=True)


def pca_image(cube, n_features: int):
    r"""Keep the ``n_features`` leading principal components of a cube.

    The spectra are centred and the covariance of the whole scene is
    diagonalised; each pixel is then written in the basis of the eigenvectors
    of the $d$ largest eigenvalues:

    $$
    \widehat{\boldsymbol{\Sigma}} = \frac{1}{N} \sum_{k=1}^{N}
      (\boldsymbol{x}_k - \boldsymbol{\mu})
      (\boldsymbol{x}_k - \boldsymbol{\mu})^{\mathrm{T}}
      = \boldsymbol{U} \boldsymbol{\Lambda} \boldsymbol{U}^{\mathrm{T}},
    \qquad
    \widetilde{\boldsymbol{x}}_k =
      \boldsymbol{U}_{d}^{\mathrm{T}} (\boldsymbol{x}_k - \boldsymbol{\mu}),
    $$

    with $N$ the number of pixels of the scene and $\boldsymbol{U}_d$ the
    columns of $\boldsymbol{U}$ belonging to
    $\lambda_1 \ge \dots \ge \lambda_d$.

    A handful of principal directions represent these scenes well, and the
    reduction is what brings the dimension into a range where a small window
    can carry a covariance at all: 200 bands against 25 samples is hopeless,
    5 bands against 25 is merely difficult.

    Returns ``(n_rows, n_columns, n_features)``.
    """
    xp = array_namespace(cube)
    n_rows, n_columns, n_bands = cube.shape
    if n_features >= n_bands:
        return cube

    flat = xp.reshape(cube, (n_rows * n_columns, n_bands))
    flat = flat - xp.mean(flat, axis=0, keepdims=True)
    covariance = flat.mT @ flat / flat.shape[0]
    _, eigenvectors = batched_eigh(covariance)
    # eigh returns ascending eigenvalues: the leading components are last.
    leading = eigenvectors[:, -n_features:]
    return xp.reshape(flat @ leading, (n_rows, n_columns, n_features))


def sliding_window_vectorize(cube, window_size: int, stride: int = 1):
    """One block of samples per pixel, from its square neighbourhood.

    Wraps :func:`hdrlib.core.xp.unfold2d`, which is GPU-native on torch
    (``torch.nn.functional.unfold``) and falls back to ``sliding_window_view``
    elsewhere.
    This is the only step of the pipeline that touches the whole image at once,
    so it is the only one where the backend can plausibly matter.

    Parameters
    ----------
    cube : Array of shape (n_rows, n_columns, n_features)
    window_size : int
        Odd, so that the window is centred on its pixel.
    stride : int, optional
        Step between two windows. One keeps every pixel.

    Returns
    -------
    Array of shape (n_pixels, window_size**2, n_features)
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd so the window has a centre")
    xp = array_namespace(cube)
    # unfold2d wants (n_times, n_channels, height, width); one "time", one
    # channel per feature.
    moved = xp.permute_dims(cube, (2, 0, 1))[None, ...]
    windows = unfold2d(moved, window_size, stride)
    # (n_pixels, 1, window**2, n_features) -> drop the time axis
    return windows[:, 0, ...]


def unvectorize_labels(
    labels: np.ndarray, n_rows: int, n_columns: int, window_size: int, stride: int = 1
) -> np.ndarray:
    """Fold per-window predictions back onto the image grid.

    The windowed image is smaller than the original by ``window_size - 1`` in
    each direction: a window needs to fit entirely inside the scene, so the
    border pixels have no prediction.
    """
    new_rows = -(-(n_rows - window_size + 1) // stride)
    new_columns = -(-(n_columns - window_size + 1) // stride)
    return labels.reshape((new_rows, new_columns))


def crop_labels(
    labels: np.ndarray, window_size: int, stride: int = 1
) -> np.ndarray:
    """Crop a ground truth to the pixels a sliding window actually predicts."""
    half = window_size // 2
    cropped = labels[half : labels.shape[0] - half, half : labels.shape[1] - half]
    if stride > 1:
        cropped = cropped[::stride, ::stride]
    return cropped


def covariance_per_pixel(windows):
    r"""Sample covariance of every window, centred on the window's own mean.

    For a window holding the $N = w^2$ spectra
    $\boldsymbol{x}_1, \dots, \boldsymbol{x}_N$ of a $w \times w$
    neighbourhood,

    $$
    \widehat{\boldsymbol{\Sigma}} = \frac{1}{N} \sum_{k=1}^{N}
    (\boldsymbol{x}_k - \boldsymbol{\mu})
    (\boldsymbol{x}_k - \boldsymbol{\mu})^{\mathrm{T}},
    \qquad \boldsymbol{\mu} = \frac{1}{N} \sum_{k=1}^{N} \boldsymbol{x}_k .
    $$

    This is the one matrix per pixel that the clustering then works on, and
    $c = d / w^2$ is the concentration ratio the corrected methods exist for.
    """
    xp = array_namespace(windows)
    centred = windows - xp.mean(windows, axis=-2, keepdims=True)
    return centred.mT @ centred / windows.shape[-2]


def prepare_scene(name, data_path, n_features, window_size, stride, backend,
                  center_windows=False):
    """Scene -> one block of neighbouring samples per pixel, plus its truth.

    Shared by the unsupervised K-means and the supervised minimum-distance
    classifier, so that the two see exactly the same covariances. The PCA is
    fitted on the whole scene and uses no label.

    Returns ``(windows, truth, image_shape, n_classes)``, ``truth`` being the
    ground truth cropped to the pixels a window is centred on.

    ``center_windows`` subtracts each window's own mean spectrum. That is what
    pyriemann's ``Covariances('scm')`` and ``('lwf')`` do by default, hence what
    the baselines of the published table went through, while its corrected
    method used the uncentred ``X^T X / n``. Centring discards the window's
    mean spectrum, the pixel's own signature, and keeps only the spread around
    it; it also costs one degree of freedom, which the corrected method has to
    be told about (``n_dof`` of :func:`riemannian_kmeans`).
    """
    from ..core.devices import Device, to_device

    cube, labels, n_classes = read_scene(name, data_path)
    # The readers hand back a numpy array whatever the backend is; every step
    # below calls into the backend module, so the cube has to cross to the
    # device here. Without this, --backend torch-cuda dies in remove_global_mean
    # on torch.mean(<numpy.ndarray>). The labels stay on the host: they are only
    # ever indexed and scored there.
    cube = to_device(cube, Device.from_str(backend))
    centred = remove_global_mean(cube)
    # Global scale normalisation. The affine-invariant distance is unchanged by
    # a common positive factor, so this is statistically free; it is not free
    # numerically, since raw radiance puts the eigenvalues around 1e8 and the
    # descents lose most of their precision before they start.
    centred = centred / centred.std()
    reduced = pca_image(centred, n_features)
    windows = sliding_window_vectorize(reduced, window_size, stride)
    if center_windows:
        xp = array_namespace(windows)
        windows = windows - xp.mean(windows, axis=1, keepdims=True)
    truth = crop_labels(labels, window_size, stride)
    return windows, truth, labels.shape, n_classes
