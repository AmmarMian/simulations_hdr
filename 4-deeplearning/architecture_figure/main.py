# The matrices of the SPDnet architecture figure (vol. I, ch. 3).
#
# A small SPDnet (34 -> 20 -> 12, reference implementation yetanotherspdnet) is
# trained to classify the crops of Salinas from the covariance of 11x11
# windows, the scene already used in chapter 2. One validation window is then
# followed through the trained network: every matrix and every spectrum of the
# figure is a value the network computed.
#
# This is an illustration, not a benchmark: windows overlap between the two
# sets, so the accuracy printed here must not be quoted.

import argparse
import os

import numpy as np
import torch

from hdrlib.core.exporter import write_prov_sidecar
from hdrlib.core.tiles import save_tile
from hdrlib.learning.hyperspectral import read_scene

from yetanotherspdnet.model import SPDnet
from yetanotherspdnet.nn.base import BiMap


def window_covariances(cube, labels, per_class, half, generator):
    """Centred covariances of windows drawn around labelled pixels."""
    rows, cols = labels.shape
    matrices, targets, pixels = [], [], []
    for label in np.unique(labels[labels > 0]):
        r, c = np.nonzero(labels == label)
        keep = (r >= half) & (r < rows - half) & (c >= half) & (c < cols - half)
        r, c = r[keep], c[keep]
        for k in generator.choice(len(r), min(per_class, len(r)), replace=False):
            x = cube[r[k] - half : r[k] + half + 1, c[k] - half : c[k] + half + 1]
            x = x.reshape(-1, cube.shape[-1])
            pixels.append(x)
            x = x - x.mean(axis=0)
            matrices.append(x.T @ x / len(x))
            targets.append(label - 1)
    return np.stack(matrices), np.array(targets), np.stack(pixels)


def write_figures(z, eps, folder):
    """Files read by the two TikZ figures: one image per matrix and a data.tex each."""
    bars = lambda values: ",".join(f"{i}/{v:.3f}" for i, v in enumerate(values))
    out = os.path.join(folder, "architecture-spdnet")
    os.makedirs(out, exist_ok=True)
    for k in ("sigma0", "w1", "sigma1", "w2", "sigma2", "log"):
        save_tile(z[k], os.path.join(out, k + ".png"))
    lines = [rf"\def\archspec{'abc'[k]}{{{bars(np.log10(z[f'spectrum{k}']))}}}" for k in range(3)]
    lines += [rf"\def\archproba{{{bars(z['proba'])}}}", rf"\def\archlabel{{{z['label']}}}",
              rf"\def\archlogeps{{{np.log10(eps):.3f}}}"]
    with open(os.path.join(out, "data.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    out = os.path.join(folder, "probleme-spdnet")
    os.makedirs(out, exist_ok=True)
    lines = []
    for row, tag in enumerate("abc"):
        x = z[f"problem_x{row}"]
        x = (x - x.mean(axis=0))[::3]  # one pixel out of three
        x = x / np.abs(x).max()
        save_tile(z[f"problem_sigma{row}"], os.path.join(out, f"probleme{row}.png"))
        curves = ",".join("{" + " ".join(f"({j},{v:.3f})" for j, v in enumerate(c)) + "}" for c in x)
        lines += [rf"\def\probspectres{tag}{{{curves}}}",
                  rf"\def\probproba{tag}{{{bars(z[f'problem_proba{row}'])}}}",
                  rf"\def\problabel{tag}{{{z[f'problem_label{row}']}}}"]
    with open(os.path.join(out, "data.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main(args):
    generator = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    cube, labels = read_scene("salinas", args.data_path)[:2]
    cube = np.asarray(cube, dtype=float)
    labels = np.asarray(labels).astype(int)
    # 204 bands averaged six by six: 34 channels, still ordered by wavelength
    cube = cube.reshape(*cube.shape[:2], 34, 6).mean(axis=-1)

    matrices, targets, pixels = window_covariances(cube, labels, args.per_class, args.half, generator)
    # a single scale for the whole set: median of the mean eigenvalue
    matrices /= np.median(np.trace(matrices, axis1=1, axis2=2) / 34)
    order = generator.permutation(len(matrices))
    n_val = len(order) // 5
    val, train = order[:n_val], order[n_val:]
    x, y = torch.tensor(matrices), torch.tensor(targets)

    net = SPDnet(
        34, args.hidden, int(targets.max()) + 1, reeig_eps=args.eps,
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        for batch in torch.as_tensor(generator.permutation(train)).split(64):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(net(x[batch]), y[batch]).backward()
            optimizer.step()
    with torch.no_grad():
        proba = net(x[val]).softmax(-1)
    correct = proba.argmax(-1) == y[val]
    print(f"accuracy, illustration only: {correct.double().mean():.3f}")

    # the window shown: correctly classified, probability closest to the median
    top = proba.max(-1).values.numpy()
    candidates = np.nonzero(correct.numpy())[0]
    shown = candidates[np.argmin(np.abs(top[candidates] - np.median(top[candidates])))]

    out = {"label": int(y[val[shown]]), "proba": proba[shown].numpy(), "sigma0": matrices[val[shown]]}
    current = out["sigma0"]
    weights = [m.weight.detach().numpy() for m in net.modules() if isinstance(m, BiMap)]
    for level, w in enumerate(weights, start=1):
        before = w.T @ current @ w
        values, vectors = np.linalg.eigh(before)
        current = (vectors * np.maximum(values, args.eps)) @ vectors.T
        out |= {f"w{level}": w, f"spectrum{level}": values[::-1], f"sigma{level}": current}
        print(f"layer {level}: {np.sum(values < args.eps)} of {len(values)} eigenvalues raised,"
              f" orthonormality {np.abs(w.T @ w - np.eye(w.shape[1])).max():.1e}")
    mean_train = matrices[train].mean(axis=0)
    total, principal = np.trace(mean_train), np.linalg.eigh(mean_train)[1][:, ::-1][:, : weights[0].shape[1]]
    print(f"variance kept by W1: {np.trace(weights[0].T @ mean_train @ weights[0]) / total:.3f},"
          f" by PCA: {np.trace(principal.T @ mean_train @ principal) / total:.5f}")
    values, vectors = np.linalg.eigh(current)
    out["log"] = (vectors * np.log(values)) @ vectors.T
    out["spectrum0"] = np.linalg.eigvalsh(out["sigma0"])[::-1]
    print("input spectrum", out["spectrum0"][[0, -1]])
    share = np.mean(np.linalg.eigvalsh(matrices) < args.eps)
    print(f"share of input eigenvalues below eps: {share:.2f}")

    # problem figure: one correctly classified window per requested crop
    # (fallow, stubble, lettuce by default), with the spectra of its pixels
    for row, crop in enumerate(args.crops):
        k = next(i for i in candidates if y[val[i]] == crop - 1)
        out |= {f"problem_x{row}": pixels[val[k]], f"problem_sigma{row}": matrices[val[k]],
                f"problem_proba{row}": proba[k].numpy(), f"problem_label{row}": crop - 1}

    os.makedirs(args.storage_path, exist_ok=True)
    stem = os.path.join(args.storage_path, "architecture")
    np.savez(stem + ".npz", eps=args.eps, **out)
    write_prov_sidecar(stem, args)
    write_figures(out, args.eps, os.path.join(args.storage_path, "figures"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage_path", default="4-deeplearning/architecture_figure/outputs")
    parser.add_argument("--data_path", default="data/hyperspectral")
    parser.add_argument("--hidden", type=int, nargs="+", default=[20, 12])
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--half", type=int, default=5)
    parser.add_argument("--crops", type=int, nargs=3, default=[4, 6, 14])
    parser.add_argument("--per_class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
