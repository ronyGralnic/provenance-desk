"""Shared fixtures. Everything runs offline: hashing embedder, scripted LLM.

Imports of later modules happen inside the fixtures, so the suite of an early
chapter (when desk.py or tracing.py do not exist yet) still collects and runs.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from provdesk.config import ROOT, Settings

if TYPE_CHECKING:
    from provdesk.desk import Desk


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return ROOT / "data"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings().with_overrides(
        state_dir=tmp_path / "state", llm="scripted", embedder="hash", opensanctions_api_key=""
    )


@pytest.fixture(scope="session")
def shared_desk(tmp_path_factory: pytest.TempPathFactory) -> Desk:
    """Read-only desk shared by tests that never write (fast: index built once)."""
    from provdesk.desk import Desk

    state = tmp_path_factory.mktemp("shared-state")
    desk = Desk(
        Settings().with_overrides(
            state_dir=state, llm="scripted", embedder="hash", opensanctions_api_key=""
        )
    )
    _ = desk.store, desk.graph, desk.trade
    return desk


@pytest.fixture
def desk(settings: Settings) -> Iterator[Desk]:
    """A fresh desk with its own persistent Chroma folder (safe to mutate)."""
    from provdesk.desk import Desk

    yield Desk(settings, persist=True)


@pytest.fixture(scope="session", autouse=True)
def _no_openai_trace_export() -> None:
    """Replace the Agents SDK's default OpenAI trace exporter for the whole session."""
    try:
        from provdesk.obs.tracing import configure_tracing
        from provdesk.privacy.pseudonymize import Pseudonymizer
    except ImportError:  # tracing arrives with the agents; before that nothing is exported
        return
    configure_tracing(Pseudonymizer("test"))
