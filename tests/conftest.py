from __future__ import annotations

import os
from urllib.parse import urlparse

import pytest
import requests.adapters
import urllib.request


def _is_local_url(url: str) -> bool:
    try:
        host = (urlparse(str(url)).hostname or "").lower()
    except Exception:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def _block_external_network_in_offline_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block accidental live HTTP egress during offline pytest runs (KOSPI_OFFLINE_TEST=1)."""
    if str(os.getenv("KOSPI_OFFLINE_TEST", "1")).strip().lower() not in {"1", "true", "yes", "on"}:
        return

    orig_adapter_send = requests.adapters.HTTPAdapter.send
    orig_urlopen = urllib.request.urlopen

    def _guarded_adapter_send(self, request, *args, **kwargs):
        url = getattr(request, "url", "")
        if _is_local_url(url):
            return orig_adapter_send(self, request, *args, **kwargs)
        raise RuntimeError(f"Offline test blocked real HTTP request: {url}")

    def _guarded_urlopen(url, *args, **kwargs):
        target = getattr(url, "full_url", url)
        if _is_local_url(str(target)):
            return orig_urlopen(url, *args, **kwargs)
        raise RuntimeError(f"Offline test blocked real urllib request: {target}")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", _guarded_adapter_send)
    monkeypatch.setattr(urllib.request, "urlopen", _guarded_urlopen)
