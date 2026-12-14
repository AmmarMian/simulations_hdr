# Does the mean matched to the model win, and by how much?
#
# prop:spdnet-moyennes-frechet identifies each mean of the batch-norm layer with
# the Fréchet mean of a geometry or a divergence: arithmetic with the left
# Kullback-Leibler (Wishart), harmonic with the right one (inverse Wishart), GAH
# with the symmetrised one. This sweep tests that head on: draw the data from a
# Wishart, then from an inverse Wishart, and see which mean wins as the degrees
# of freedom grow. As df grows both laws concentrate on their class centres and
# the choice of mean should matter less, so the mechanism should appear as a
# gradient rather than as two points.
#
# Data: spdnet_datasets.synthetic.WishartSimulator (main), whose Wishart and
# inverse-Wishart draws both have the class centre as arithmetic mean, so only
# the law changes between the two panels. Model and training are those of the
# eusipco_2026 simulation (src/eusipco_2026/simulation/{model,trainer}.py),
# ported here so that the experiment depends on the two public libraries only:
# BatchNorm -> LogEig -> Linear, SGD (Nesterov, momentum 0.9) with a linear
# warm-up from 1e-6 to 0.05 over 5 epochs then ReduceLROnPlateau (x0.75 after 5
# flat epochs), at most 150 epochs, early stopping after 50 epochs without a
# better validation accuracy. One deviation: the test accuracy is measured at
# the epoch of best validation accuracy (eusipco_2026 tested the last weights).

import argparse
import copy
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
from joblib import Parallel, delayed

from hdrlib.core.exporter import save_tikz, write_prov_sidecar
from hdrlib.core.plot_style import apply_style
from spdnet_datasets.synthetic import WishartSimulator, create_dataloaders
from yetanotherspdnet.nn import BatchNormSPDMean, LogEig

MODELS = {"wishart": "Wishart", "inverse_wishart": "Wishart inverse"}

MEANS = {
    "arithmetic": "arithmétique",
    "harmonic": "harmonique",
    "geometric_arithmetic_harmonic": r"\textsc{gah}",
    "adaptive_geometric_arithmetic_harmonic": r"\textsc{armagnac}",
    "affine_invariant": "géométrique",
    "log_euclidean": "log-euclidienne",
}


class SimpleSPDNet(torch.nn.Module):
    """BatchNorm -> LogEig -> Linear, as in eusipco_2026."""

    def __init__(self, size, n_classes, mean):
        super().__init__()
        self.bn = BatchNormSPDMean(size, mean_type=mean)
        self.logeig = LogEig()
        self.classifier = torch.nn.Linear(size * size, n_classes, dtype=torch.float64)

    def forward(self, x):
        x = self.logeig(self.bn(x))
        return self.classifier(x.reshape(x.shape[0], -1))


def _accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def train_and_test(model, train, val, test, args):
    """eusipco_2026 trainer: warm-up then plateau, early stopping on validation accuracy."""
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6, momentum=0.9, nesterov=True)
    criterion = torch.nn.CrossEntropyLoss()
    best, best_state, bad, plateau_best, plateau_bad = -1.0, None, 0, None, 0
    epochs = 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for x, y in train:
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
        val_acc = _accuracy(model, val)
        epochs = epoch
        # learning rate: linear warm-up, then ReduceLROnPlateau on the validation accuracy
        if epoch <= args.warmup_epochs:
            lr = 1e-6 + epoch / args.warmup_epochs * (args.target_lr - 1e-6)
        else:
            lr = optimizer.param_groups[0]["lr"]
            if plateau_best is None or val_acc > plateau_best:
                plateau_best, plateau_bad = val_acc, 0
            else:
                plateau_bad += 1
                if plateau_bad >= 5:
                    lr, plateau_bad = max(lr * 0.75, 1e-6), 0
        for group in optimizer.param_groups:
            group["lr"] = lr
        if val_acc > best:
            best, best_state, bad = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.early_stopping_patience:
                break
    model.load_state_dict(best_state)
    return _accuracy(model, test), best, epochs


def one_fit(df, law, mean, seed, args):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    simulator = WishartSimulator(
        n_features=args.matrix_size, n_classes=args.n_classes,
        n_per_class=args.n_samples_per_class, distribution=law, df=df,
        class_centres="spectral",
        centre_options={"conditioning": args.conditioning,
                        "class_separation_ratio": args.separation},
    )
    result = simulator.sample(seed=seed)
    train, val, test, n_classes = create_dataloaders(
        result.data, result.labels, batch_size=args.batch_size, seed=seed)
    model = SimpleSPDNet(args.matrix_size, n_classes, mean)
    test_acc, val_acc, epochs = train_and_test(model, train, val, test, args)
    return df, law, mean, seed, test_acc, val_acc, epochs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Accuracy of each batch-norm mean against the degrees of freedom of the "
        "Wishart / inverse-Wishart model that generated the data."
    )
    parser.add_argument("--df", type=int, nargs="+", default=[72, 96, 160, 320, 640],
                        help="Degrees of freedom (> matrix_size + 1 for the inverse Wishart).")
    parser.add_argument("--means", type=str, nargs="+", default=list(MEANS))
    parser.add_argument("--matrix-size", type=int, default=64)
    parser.add_argument("--n-classes", type=int, default=3)
    parser.add_argument("--n-samples-per-class", type=int, default=120)
    parser.add_argument("--conditioning", type=float, default=100.0)
    parser.add_argument("--separation", type=float, default=0.3,
                        help="class_separation_ratio of spectral_centres. 0.01 (its default) leaves\n"
                             "the classes at chance; 0.3 gives 50 to 95 %% across df (calibrated 2026-12-14).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1011])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--target-lr", type=float, default=0.05)
    parser.add_argument("--early-stopping-patience", type=int, default=50)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--storage_path", type=str, default="outputs/wishart_model")
    parser.add_argument("--show-interactive", action="store_true")
    parser.add_argument("--export", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--axis_width", type=str, default="0.45\\textwidth")
    parser.add_argument("--axis_height", type=str, default="4.6cm")
    parser.add_argument("--seed", type=int, default=42, help="Unused; for provenance.")
    args = parser.parse_args()

    if args.show_interactive:
        apply_style()
    os.makedirs(args.storage_path, exist_ok=True)

    jobs = [(df, law, mean, seed) for df in args.df for law in MODELS
            for mean in args.means for seed in args.seeds]
    print(f"{len(jobs)} fits on {args.n_jobs} processes", flush=True)
    rows = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(one_fit)(*job, args) for job in jobs)

    accuracies = defaultdict(list)
    with open(os.path.join(args.storage_path, "fits.tsv"), "w") as f:
        f.write("df\tlaw\tmean\tseed\ttest_acc\tbest_val_acc\tepochs\n")
        for df, law, mean, seed, acc, val, ep in rows:
            accuracies[(df, law, mean)].append(acc)
            f.write(f"{df}\t{law}\t{mean}\t{seed}\t{acc:.4f}\t{val:.4f}\t{ep}\n")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.4), sharey=True)
    for axis, (law, title) in zip(axes, MODELS.items()):
        for index, mean in enumerate(args.means):
            mu = [100 * np.mean(accuracies[(df, law, mean)]) for df in args.df]
            sd = [100 * np.std(accuracies[(df, law, mean)]) for df in args.df]
            axis.errorbar(args.df, mu, yerr=sd, color=f"C{index}", linewidth=1.3,
                          marker="o", markersize=3, capsize=2, label=MEANS[mean])
        axis.set_xscale("log")
        axis.set_xlabel("degrés de liberté")
        axis.set_title(f"données {title}")
    axes[0].set_ylabel(r"précision de test (\%)")
    axes[0].legend()
    fig.tight_layout()

    print()
    print(f"{'df':>6s} {'loi':>16s}  " + "  ".join(f"{MEANS[m][:12]:>13s}" for m in args.means))
    for df in args.df:
        for law, title in MODELS.items():
            print(f"{df:6d} {title:>16s}  " + "  ".join(
                f"{100 * np.mean(accuracies[(df, law, m)]):12.1f}%" for m in args.means))

    np.savez(
        os.path.join(args.storage_path, "results.npz"),
        df=np.array(args.df), means=np.array(args.means), models=np.array(list(MODELS)),
        accuracies=np.array([[[accuracies[(df, law, m)] for m in args.means]
                              for law in MODELS] for df in args.df]),
    )
    if args.export:
        figure_path = os.path.join(args.storage_path, "wishart_model.tex")
        save_tikz(figure_path, axis_width=args.axis_width, axis_height=args.axis_height)
        write_prov_sidecar(figure_path, args)
    if args.show_interactive:
        plt.show()
