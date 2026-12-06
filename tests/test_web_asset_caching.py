"""The web app's content-named files are cached by the browser; nothing else is.

A browser that opens the studio over a network asked for every script again on
each visit. The build names those files by their content, so a served one can be
kept for good. A miss is never marked: a file that is not there yet (a build in
progress) must be asked for again.
"""

import os
import sys

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path))
    import main

    def served(request):
        return PlainTextResponse("ok")

    def missing(request):
        return PlainTextResponse("no", status_code=404)

    def own_policy(request):
        return PlainTextResponse("ok", headers={"cache-control": "no-cache"})

    app = Starlette(
        routes=[
            Route("/assets/index-abc123.js", served),
            Route("/assets/gone-abc123.js", missing),
            Route("/assets/own-abc123.js", own_policy),
            Route("/profiles", served),
            Route("/", served),
        ]
    )
    return TestClient(main.BackendMarkerMiddleware(app))


def test_a_served_asset_is_kept_by_the_browser(client):
    assert client.get("/assets/index-abc123.js").headers["cache-control"] == "public, max-age=31536000, immutable"


def test_a_missing_asset_stays_retryable(client):
    res = client.get("/assets/gone-abc123.js")
    assert res.status_code == 404
    assert "cache-control" not in res.headers


def test_a_route_that_sets_its_own_policy_keeps_it(client):
    assert client.get("/assets/own-abc123.js").headers["cache-control"] == "no-cache"


@pytest.mark.parametrize("path", ["/", "/profiles"])
def test_the_page_and_the_api_are_not_marked(client, path):
    assert "cache-control" not in client.get(path).headers
