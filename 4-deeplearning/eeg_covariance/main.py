# Covariance of one EEG trial, drawn next to the electrodes (vol. I, ch. 3).
#
# Subject 1 of the PhysioNet motor imagery data set (EEGMMIDB), run 4: the
# subject imagines closing the left or the right fist. The recording is
# referenced to the average of its 64 electrodes, filtered between 8 and 32 Hz
# (the band of the federated experiments of the chapter), and one trial is kept
# on the 19 electrodes of the 10-20 system. Channels are scaled to unit
# variance, so that the matrix drawn holds correlation coefficients.

import argparse
import os
import urllib.request

import mne
import numpy as np

from hdrlib.core.exporter import write_prov_sidecar
from hdrlib.core.tiles import save_tile

URL = "https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf"
# front to back, left to right on each row
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4",
            "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def main(args):
    path = os.path.join(args.data_path, "S001R04.edf")
    if not os.path.exists(path):
        os.makedirs(args.data_path, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    raw = mne.io.read_raw_edf(path, preload=True, verbose="error")
    mne.datasets.eegbci.standardize(raw)
    raw.set_montage("colin27_1020", on_missing="ignore")
    raw.set_eeg_reference("average", verbose="error")
    raw.filter(args.low, args.high, verbose="error")

    onsets = [a["onset"] for a in raw.annotations if a["description"] == "T1"]
    start = int(onsets[args.trial] * raw.info["sfreq"])
    stop = start + int(args.duration * raw.info["sfreq"])
    x = raw.copy().pick(CHANNELS).reorder_channels(CHANNELS).get_data()[:, start:stop]
    x = x - x.mean(axis=1, keepdims=True)
    x /= x.std(axis=1, keepdims=True)
    cov = x @ x.T / x.shape[1]

    # azimuthal projection of the electrodes: angle kept, radius = arc length
    position = raw.get_montage().get_positions()["ch_pos"]
    xyz = np.array([position[c] for c in CHANNELS])
    xyz = xyz - np.array([0.0, np.mean([position[c][1] for c in ("T7", "T8")]), 0.0])
    theta = np.arctan2(np.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2])
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    xy = np.c_[theta * np.cos(phi), theta * np.sin(phi)]
    xy /= np.abs(xy[CHANNELS.index("T8"), 0])

    values = np.linalg.eigvalsh(cov)
    print("trial", args.trial, "samples", x.shape[1], "eigenvalues", values[0], values[-1])
    i, j = np.triu_indices(len(CHANNELS), 1)
    order = np.argsort(-np.abs(cov[i, j]))[:12]
    print([(CHANNELS[i[k]], CHANNELS[j[k]], round(cov[i[k], j[k]], 2)) for k in order])
    os.makedirs(args.storage_path, exist_ok=True)
    stem = os.path.join(args.storage_path, "eeg")
    np.savez(stem + ".npz", x=x, cov=cov, xy=xy, channels=CHANNELS, sfreq=raw.info["sfreq"])
    write_prov_sidecar(stem, args)

    # files read by the TikZ figure
    out = os.path.join(args.storage_path, "figures", "eeg-covariance")
    os.makedirs(out, exist_ok=True)
    save_tile(cov, os.path.join(out, "cov.png"), root=False)
    shown = x[:, : int(args.shown * raw.info["sfreq"])]
    lines = [r"\def\eegelectrodes{%s}" % ",".join(f"{c}/{u:.3f}/{v:.3f}" for c, (u, v) in zip(CHANNELS, xy))]
    links = sorted(((abs(cov[a, b]), cov[a, b], a, b) for a, b in zip(i, j) if abs(cov[a, b]) >= args.threshold))
    lines.append(r"\def\eegliens{%s}" % ",".join(
        f"{CHANNELS[a]}/{CHANNELS[b]}/{'figA' if c > 0 else 'figB'}/{w:.2f}" for w, c, a, b in links))
    curves = ["{" + " ".join(f"({t},{v:.2f})" for t, v in enumerate(row)) + "}" for row in shown]
    lines.append(r"\def\eegsignaux{%s}" % ",".join(f"{k}/{c}" for k, c in enumerate(curves)))
    with open(os.path.join(out, "data.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(len(links), "links above", args.threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage_path", default="4-deeplearning/eeg_covariance/outputs")
    parser.add_argument("--data_path", default="data/eeg")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--low", type=float, default=8.0)
    parser.add_argument("--high", type=float, default=32.0)
    parser.add_argument("--shown", type=float, default=1.0, help="seconds of signal drawn")
    parser.add_argument("--threshold", type=float, default=0.55, help="smallest |correlation| drawn as a link")
    parser.add_argument("--seed", type=int, default=0, help="unused: the figure is deterministic")
    main(parser.parse_args())
