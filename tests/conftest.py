import pytest

from craei import storage


@pytest.fixture(autouse=True)
def _storage_roots_in_tmp(tmp_path_factory):
    """Writers of raw data and cache accept only the storage directories; in tests that is pytest's base temp."""
    previous = storage._allowed
    storage.set_allowed_roots([tmp_path_factory.getbasetemp()])
    yield
    storage.set_allowed_roots(previous)


# Public repository: tests that need files kept out of it are skipped with an explicit reason (plant-level tables of E4, internal audit notes).
import pathlib as _pl

import pytest as _pytest

_ROOT = _pl.Path(__file__).resolve().parents[1]
_PRIVATE = {
    "tests/test_figs_v3.py": "figures read plant-level tables that are not redistributed (E4); reproduce them from the code and the sources",
    "tests/test_figs_v4.py": "figures read plant-level tables that are not redistributed (E4); reproduce them from the code and the sources",
    "tests/test_figs_x.py": "reads plant-level tables that are not redistributed (E4); reproduce them from the code and the sources",
}
_AUDIT = {"test_real_repo_has_zero_unresolved_reads", "test_preflight_reports_the_closure", "test_real_repo_other_extensions_have_no_unresolved_reads"}


def pytest_collection_modifyitems(config, items):
    for it in items:
        rel = it.nodeid.split("::")[0].replace("\\", "/")
        if rel in _PRIVATE:
            it.add_marker(_pytest.mark.skip(reason=_PRIVATE[rel]))
        elif it.name in _AUDIT and not (_ROOT / "docs" / "audits").exists():
            it.add_marker(_pytest.mark.skip(reason="needs the internal audit notes (docs/audits), not in the public repository"))
