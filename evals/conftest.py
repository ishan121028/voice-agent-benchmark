import pytest

from backend.core.evidence import Snapshot
from backend.core.llm import RuleBasedLLM
from backend.core.service import ResearchService
from backend.core.tools import FixtureProvider
from backend.core.trace import Tracer


@pytest.fixture(scope="session")
def snapshot() -> Snapshot:
    return Snapshot.load()


@pytest.fixture
def evidence(snapshot):
    return {e.id: e for c in snapshot.companies for e in c.evidence}


@pytest.fixture
def make_service(snapshot):
    def _make(llm=None, **provider_kwargs):
        provider = FixtureProvider(snapshot, **provider_kwargs)
        service = ResearchService(llm or RuleBasedLLM(), provider, today=provider.today, tracer=Tracer())
        service.provider = provider
        return service

    return _make
