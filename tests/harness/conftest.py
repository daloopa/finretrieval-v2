"""Shared fixtures for harness tests."""

import pytest


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def no_real_dns(monkeypatch):
    """Harness tests never resolve real hostnames: every name resolves to one public address.

    IP literals are vetted without the resolver, so the SSRF tests still see them as-is.
    """
    import finretrieval_v2.harness.collection.collectors.harness.tools.netguard as netguard

    async def fake_resolver(host, port):
        return ["93.184.216.34"]

    monkeypatch.setattr(netguard, "system_resolver", fake_resolver)
