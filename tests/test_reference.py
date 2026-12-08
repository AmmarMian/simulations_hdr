"""Compare hdrlib against the frozen reference outputs (see tests/reference/harness.py)."""

import pytest

from tests.reference.harness import (
    DATA_DIR,
    REFERENCE_FOR,
    STRICT_READY,
    available_backends,
    compare,
    load_cases,
    load_reference,
    run_case,
)

_CASES = load_cases()
_AVAILABLE = set(available_backends())
_RECORDED = sorted(p.stem for p in DATA_DIR.glob("*.npz"))
_REFS = {b: load_reference(b)[0] for b in _RECORDED if b in _AVAILABLE}

# array-api-strict is checked against numpy's references, for the cases
# listed in harness.STRICT_READY (those already migrated to the standard).
for _b, _src in REFERENCE_FOR.items():
    if _b in _AVAILABLE and _src in _REFS:
        _REFS[_b] = _REFS[_src]
        _RECORDED.append(_b)

_PARAMS = [
    pytest.param(b, name, id=f"{b}:{name}")
    for b in _RECORDED
    for name, c in _CASES.items()
    if (c.backends is None or b in c.backends or (b in REFERENCE_FOR and REFERENCE_FOR[b] in c.backends))
    and (b not in REFERENCE_FOR or name.startswith(tuple(STRICT_READY)))
]


@pytest.mark.parametrize("backend,name", _PARAMS)
def test_reference(backend, name):
    if backend not in _AVAILABLE:
        pytest.skip(f"{backend} not available here")
    ref = _REFS[backend]
    if name not in ref:
        pytest.skip("no reference recorded for this case yet")
    errs = compare(name, ref[name], run_case(_CASES[name], backend), _CASES[name].tol)
    assert not errs, "\n".join(errs)


def test_no_reference_orphaned():
    """A recorded case must not silently disappear (renamed or deleted)."""
    for b, ref in _REFS.items():
        if b in REFERENCE_FOR:
            continue
        orphans = sorted(set(ref) - set(_CASES))
        assert not orphans, f"{b}: recorded cases with no definition: {orphans}"
