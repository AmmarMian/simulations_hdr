"""Write tests/reference/graph_factor.npz from the published ECML23 code.

Run in an environment that has the reference repository and its dependencies
(pymanopt 2.2, scikit-learn), not in the simulations environment:

    python make_reference.py /path/to/graphfactormodel tests/reference/graph_factor.npz

The fixtures are cost, Euclidean gradient (Sigma and factor coordinates),
Riemannian gradient and horizontal projection at fixed random points of the
animals data, for one Gaussian and one Student configuration. HEAD of the
repository is used: its horizontal projection is the correct one (the 2023
commit c9489d3 has the error described in hdrlib/learning/graphs.py).
"""
import sys

import numpy as np
import scipy.io

sys.path.insert(0, sys.argv[1])
from src.elliptical import tRealCentered  # noqa: E402
from src.factormodel_manifold import FactorModel, FactorModel2SPD  # noqa: E402
from src.sparse_penalties import SparsePenalty_SPDInv_Elementwise, l1Smooth  # noqa: E402

data = scipy.io.loadmat(f"{sys.argv[1]}/data/animals.mat")["data"].T.astype(float)
X = data - data.mean(axis=0)
n, p = X.shape
k = 5
rng = np.random.default_rng(2023)
out = {"X": X, "k": k}
for tag, df, lam, eps in [("gauss", 1e3, 0.3, 1e-3), ("student", 5.0, 0.7, 1e-2)]:
    f = tRealCentered(X, df=df) + lam * SparsePenalty_SPDInv_Elementwise(l1Smooth(eps), p)
    A = rng.standard_normal((p, p))
    sigma = A @ A.T / p + np.eye(p)
    man = FactorModel(p, k)
    U = np.linalg.qr(rng.standard_normal((p, k)))[0]
    B = rng.standard_normal((k, k))
    S = B @ B.T + np.eye(k)
    d = rng.uniform(0.5, 2.0, p)
    theta = [U, S, d]
    fac = f.compose(FactorModel2SPD())
    eg = fac.euclidean_gradient(theta)
    amb = [rng.standard_normal((p, k)), rng.standard_normal((k, k)), rng.standard_normal(p)]
    proj = man.projection(theta, amb)
    out.update({
        f"{tag}_params": np.array([df, lam, eps]),
        f"{tag}_sigma": sigma,
        f"{tag}_cost": f.cost(sigma),
        f"{tag}_egrad": f.euclidean_gradient(sigma),
        f"{tag}_U": U, f"{tag}_S": S, f"{tag}_d": d,
        f"{tag}_factor_cost": fac.cost(theta),
        **{f"{tag}_factor_egrad{i}": np.asarray(eg[i]) for i in range(3)},
        **{f"{tag}_factor_rgrad{i}": np.asarray(r) for i, r in enumerate(man.euclidean_to_riemannian_gradient(theta, eg))},
        **{f"{tag}_amb{i}": a for i, a in enumerate(amb)},
        **{f"{tag}_proj{i}": np.asarray(q) for i, q in enumerate(proj)},
    })
np.savez(sys.argv[2], **out)
print("wrote", sys.argv[2])
