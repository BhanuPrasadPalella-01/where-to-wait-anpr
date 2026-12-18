"""Officer login and roles (server/officers.py) on the real dashboard server, in the smoke-test style.

The session's server_app (tests/conftest.py) runs with no officers configured; the `secured` fixture swaps
in a WTW_OFFICERS list for one test and puts the open setting back afterwards.
"""
import pytest

from server.officers import ANONYMOUS, Officer, Officers, parse

pytest.importorskip("httpx")  # fastapi.testclient needs it (requirements-test.txt)
from fastapi.testclient import TestClient  # noqa: E402

RAO, DESK = "rao-token-5d1f", "desk-token-88ce"
SPEC = f"SI Rao:officer:{RAO}, Front desk:viewer:{DESK}"
PLATE = "TS09EK4417"


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_parse_and_identify():
    assert parse(SPEC) == {RAO: Officer("SI Rao", "officer"), DESK: Officer("Front desk", "viewer")}
    assert parse("") == {}
    o = Officers(SPEC)
    assert o.enabled
    assert o.identify(f"Bearer {RAO}") == Officer("SI Rao", "officer")
    assert o.identify(f"bearer  {DESK} ") == Officer("Front desk", "viewer")
    for bad in (None, "", RAO, f"Basic {RAO}", "Bearer ", "Bearer nope"):
        assert o.identify(bad) is None, bad
    assert Officers("").identify(None) == ANONYMOUS  # login off: everybody is the anonymous officer
    assert Officers.allows(Officer("x", "officer"), "viewer") and not Officers.allows(Officer("x", "viewer"), "officer")


@pytest.mark.parametrize("spec", ["SI Rao:officer", "SI Rao:admin:tok", ":officer:tok", "a:viewer:tok,b:officer:tok"])
def test_malformed_spec_is_refused_without_showing_the_token(spec):
    with pytest.raises(ValueError) as e:
        parse(spec)
    assert "tok" not in str(e.value).replace("token", "")


@pytest.fixture
def secured(server_app):
    old = server_app.officers
    server_app.officers = Officers(SPEC)
    yield TestClient(server_app.app)
    server_app.officers = old


def test_open_demo_needs_no_token(server_app):
    c = TestClient(server_app.app)
    assert c.post("/api/case", json={"plate": PLATE}).json()["ok"]
    assert c.get("/api/audit").status_code == 200
    assert c.post("/api/reject").json() == {"ok": True}


def test_no_or_unknown_token_is_401(secured):
    for headers in ({}, bearer("wrong")):
        r = secured.post("/api/case", json={"plate": PLATE}, headers=headers)
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
        assert secured.get("/api/audit", headers=headers).status_code == 401
        assert secured.get("/api/vehicles", headers=headers).status_code == 401


def test_viewer_reads_but_cannot_act(secured):
    assert secured.get("/api/audit", headers=bearer(DESK)).status_code == 200
    assert secured.get("/api/vehicles", headers=bearer(DESK)).status_code == 200
    assert secured.get("/api/alerts", headers=bearer(DESK)).status_code == 200
    for path in ("/api/approve", "/api/reject", "/api/demo/start", f"/api/cases/{PLATE}/close",
                 "/api/camera/random_offline", "/api/vehicles/1/close"):
        r = secured.post(path, headers=bearer(DESK))
        assert r.status_code == 403 and "Front desk is a viewer" in r.json()["detail"], path


def test_officer_acts_and_is_named_in_the_audit_log(secured):
    h = bearer(RAO)
    assert secured.post("/api/case", json={"plate": PLATE}, headers=h).json()["ok"]
    assert secured.post(f"/api/cases/{PLATE}/severity?value=4", headers=h).json() == {"ok": True}
    v = secured.post("/api/vehicles", headers=h, json={"plate": "AP28CX1234", "case_no": "CR-9/2026",
                                                       "offence": "theft", "officer": "SI Naidu"}).json()
    assert secured.post(f"/api/vehicles/{v['id']}/close", headers=h).json() == {"ok": True}
    log = secured.get("/api/audit?limit=20", headers=h).json()
    mine = {e["kind"]: e["actor"] for e in log if e["actor"] == "SI Rao"}
    assert {"case", "register", "close"} <= set(mine), log
    # the form's officer in charge stays on the vehicle record; the audit names who was logged in
    assert secured.get("/api/vehicles?all=true", headers=h).json()[0]["officer"] == "SI Naidu"


def test_edge_unit_and_search_endpoints_stay_open(secured):
    assert secured.get("/api/hotlist").status_code == 200        # edge nodes poll it; their reads are signed
    assert secured.get("/api/units/nobody").status_code == 404   # unit phones: a lookup, not a 401
    assert secured.get("/").status_code == 200 and secured.get("/auth.js").status_code == 200
