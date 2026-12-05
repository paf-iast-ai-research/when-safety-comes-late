"""Test-session hooks and shared fixtures.

* Tests marked ``omnisafe`` are skipped when the pinned stack is not installed.
* ``keys_open`` and ``pin_open``: every PENDING key is answered (configs.registered.ANSWERED_QUESTIONS,
  docs/DECISIONS.md of 2026-10-02), so a test of what the code does while a key is open pins that key open
  explicitly, whatever keys R.ANSWERED_QUESTIONS lists. A test module may define its own ``keys_open``.
* ``forget_modules``: modules removed as in a fresh process, and put back at teardown.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Callable

import pytest

from configs import registered as R


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if importlib.util.find_spec("omnisafe") is not None:
        return
    skip = pytest.mark.skip(reason="needs the pinned OmniSafe stack (omnisafe is not installed)")
    for item in items:
        if "omnisafe" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def keys_open(monkeypatch) -> None:
    """Every PENDING key open (configs.registered.ANSWERED_QUESTIONS empty): the test reads what the code does only
    while a key is open (a gate holds, a verdict waits, the other reading is computed)."""
    monkeypatch.setattr(R, "ANSWERED_QUESTIONS", frozenset())


@pytest.fixture
def pin_open(monkeypatch) -> Callable[..., None]:
    """``pin_open(*keys)``: those PENDING keys open, every other key as the repository answers it."""

    def pin(*keys: str) -> None:
        unknown = [key for key in keys if key not in R.PENDING]
        assert not unknown, f"not PENDING keys: {unknown}"
        monkeypatch.setattr(R, "ANSWERED_QUESTIONS", frozenset(R.ANSWERED_QUESTIONS) - set(keys))

    return pin


@pytest.fixture
def forget_modules(monkeypatch) -> Callable[..., None]:
    """``forget_modules(*names)``: those modules leave sys.modules and their parent package's attributes, as in a
    fresh process that has not imported them; both are restored at teardown. Removing only the sys.modules entry
    leaks: a module imported again during the test stays bound to its package, so that later
    ``import results.ledger_schema as m`` (the package attribute) and ``from results.ledger_schema import f``
    (sys.modules) reach two different modules."""

    def forget(*names: str) -> None:
        for name in names:
            parent, _, child = name.rpartition(".")
            monkeypatch.delitem(sys.modules, name, raising=False)
            if parent in sys.modules:
                monkeypatch.delattr(sys.modules[parent], child, raising=False)

    return forget
