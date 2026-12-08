"""Harness self-check: one trivial case plus one that is expected to raise."""

from hdrlib.core.estimation import SCMEstimator
from tests.reference.harness import case, crandn, put


@case("smoke.scm_complex")
def _(backend):
    X = crandn(0, (3, 40, 4))
    return {"cov": SCMEstimator(backend_name=backend).compute(put(X, backend))}


@case("smoke.raises", backends=("numpy",))
def _(backend):
    raise TypeError("expected refusal")
