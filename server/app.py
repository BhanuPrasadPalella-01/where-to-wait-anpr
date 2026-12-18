"""Dashboard server: FastAPI + WebSocket around the ControlRoom.

Run:  .venv/bin/python -m uvicorn server.app:app --port 8000
Edge cameras post signed, numbered plate reads to POST /api/edge/read (server/messages.py);
POST /api/sighting is an unsigned manual entry, refused when WTW_EDGE_KEY is set.
With $WTW_OFFICERS set, the officer endpoints need a token (server/officers.py): reading the registry,
alerts and audit log needs a viewer or officer, every change needs an officer. Edge, unit-phone, search
and page endpoints stay open (edge reads are signed instead).
The map is $WTW_GRAPH (else data/city_graph.json) and the store $WTW_DB (else data/control_room.db),
so the whole app also runs on a synthetic graph with an in-memory store (tests/test_app_smoke.py).
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import time

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ValidationError

from .control_room import ControlRoom
from .db import ACTOR, Database, default_db_path
from .messages import KEY_ENV, TIME_HEADER, TIME_SIG_HEADER, load_key
from .officers import Officer, Officers
from .search import DATA as SEARCH_DATA, SearchIndex

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # the control-room clock (clock() below) runs while the server does and stops with it
    task = asyncio.create_task(clock())
    yield
    task.cancel()


app = FastAPI(title="Where to Wait — control room", lifespan=lifespan)
db = Database(default_db_path())  # registry, sightings, reads, routes, alerts, audit log
room = ControlRoom(db=db, edge_key=load_key())  # set WTW_EDGE_KEY to require signed edge reads
search = SearchIndex()  # Vehicle Search page over the four RoundaboutHD cameras
officers = Officers()  # set WTW_OFFICERS to require officer tokens (unset: the open tabletop demo)
state = {"speed": 5.0, "running": False, "show_truth": True}
clients: set[WebSocket] = set()


def require(role: str):
    """Dependency: the caller's token must name an officer with at least this role (401 / 403 otherwise).
    Async on purpose: the audit actor it sets then carries into the endpoint's worker thread."""
    async def check(authorization: str | None = Header(None)) -> Officer:
        who = officers.identify(authorization)
        if who is None:
            raise HTTPException(401, "officer token required (Authorization: Bearer <token>)",
                                headers={"WWW-Authenticate": "Bearer"})
        if not officers.allows(who, role):
            raise HTTPException(403, f"{who.name} is a {who.role}; this needs the {role} role")
        if officers.enabled:
            ACTOR.set(who.name)
        return who
    return check


VIEWER, OFFICER = [Depends(require("viewer"))], [Depends(require("officer"))]


class SightingIn(BaseModel):
    camera: int
    plate: str | None = None
    score: float = 1.0
    t: float | None = None


class CaseIn(BaseModel):
    plate: str
    severity: float | None = None
    add: bool = False   # keep the cases already open (several suspects share the units)


class VehicleIn(BaseModel):
    plate: str
    case_no: str
    offence: str
    officer: str
    colour: str = ""
    vehicle_type: str = ""
    make_model: str = ""
    severity: int = 3
    notes: str = ""


class EdgeRegister(BaseModel):
    name: str
    role: str = "route"
    junction: int | None = None


class EdgeRead(BaseModel):
    name: str
    junction: int
    plate: str
    conf: float | None = None
    matched: bool = False
    hotlist_plate: str | None = None
    score: float = 0.0
    thumb: str | None = None
    colour: str | None = None        # attribute check (edge/attributes.py)
    vehicle_type: str | None = None
    plate_score: float | None = None
    attr: dict | None = None
    captured_at: float | None = None
    boot: str | None = None   # signed, numbered messages: see server/messages.py
    seq: int | None = None
    sig: str | None = None


frames: dict[str, bytes] = {}


class Settings(BaseModel):
    speed: float | None = None
    show_truth: bool | None = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/auth.js")
def auth_js():
    # officer login for the dashboard pages: asks for the token on the first 401 (server/officers.py)
    return FileResponse(STATIC / "auth.js", media_type="text/javascript")


@app.get("/search")
def search_page():
    return FileResponse(STATIC / "search.html")


def _need_search():
    # every /api/search endpoint answers 404 with what to run (not a 500) until the tracks are built
    if not search.ok:
        return JSONResponse({"error": "run scripts/roundabout_fullpass.py first"}, status_code=404)


@app.get("/vehicles")
def vehicles_page():
    return FileResponse(STATIC / "vehicles.html")


@app.get("/api/search/overview")
def search_overview():
    return _need_search() or search.overview()


@app.get("/api/search/meta")
def search_meta():
    return _need_search() or search.meta()


@app.get("/api/search/video/{cam}")
def search_video(cam: int):
    path = SEARCH_DATA / "web" / f"cam{cam}.mp4"
    if not path.exists():
        return JSONResponse({"error": "run scripts/roundabout_web_video.py first"}, status_code=404)
    return FileResponse(path, media_type="video/mp4")  # supports Range, so the players can seek


@app.get("/api/search/boxes/{cam}")
def search_boxes(cam: int, t0: float, t1: float):
    if (missing := _need_search()) or cam not in search.tracks:
        return missing or JSONResponse({"error": f"no camera {cam}"}, status_code=404)
    return search.boxes(cam, t0, min(t1, t0 + 90))


@app.get("/api/search/pick/{cam}")
def search_pick(cam: int, t: float, x: float, y: float):
    if (missing := _need_search()) or cam not in search.tracks:
        return missing or JSONResponse({"error": f"no camera {cam}"}, status_code=404)
    tid = search.pick(cam, t, x, y)
    if tid is None:
        return JSONResponse({"error": "no vehicle there"}, status_code=404)
    return search.search_from(cam, tid)


@app.get("/api/search/track/{cam}/{track}")
def search_track(cam: int, track: int):
    if missing := _need_search():
        return missing
    if track not in search.tracks.get(cam, {}):
        return JSONResponse({"error": f"C{track} is not a track in camera {cam}"}, status_code=404)
    return search.search_from(cam, track)


@app.get("/api/search/label/{number}")
def search_label(number: int):
    return _need_search() or search.by_label(number)


@app.get("/api/search/truth/{vid}")
def search_truth(vid: int):
    if missing := _need_search():
        return missing
    r = search.ground_truth(vid)
    return r if r["stops"] else JSONResponse({"error": f"vehicle {vid} is not in the ground truth"}, status_code=404)


@app.get("/api/search/crop/{cam}/{track}")
def search_crop(cam: int, track: int):
    if missing := _need_search():
        return missing
    jpg = search.crop(cam, track)
    return Response(jpg, media_type="image/jpeg") if jpg else JSONResponse({"error": "no crop"}, status_code=404)


@app.post("/api/demo/start", dependencies=OFFICER)
def demo_start(held_out: bool = False, seed: int | None = None):
    room.reset(seed)
    room.start_demo(held_out=held_out)
    state["running"] = True
    return {"ok": True, "seed": room.seed}


@app.post("/api/case", dependencies=OFFICER)
def open_live_case(c: CaseIn):
    """Live mode: the officer enters the wanted plate; only real camera reads drive the map."""
    if not (c.add and room.cases):
        room.reset(room.seed)
    room.open_case(c.plate, severity=c.severity, add=c.add)
    state["running"] = True
    state["speed"] = 10.0  # tabletop scale: 1 real second = 10 city seconds (toy car vs real junction distances)
    return {"ok": True, "plate": room.case["plate"]}


@app.post("/api/cases/{plate}/severity", dependencies=OFFICER)
def case_severity(plate: str, value: float):
    """Officer-set weight of one case in the shared plan (1 = minor ... 5 = violent)."""
    if not 0 < value <= 10:
        return JSONResponse({"error": "severity must be in (0, 10]"}, status_code=400)
    return {"ok": room.set_severity(plate, value)}


@app.post("/api/cases/{plate}/focus", dependencies=OFFICER)
def case_focus(plate: str):
    return {"ok": room.focus(plate)}


@app.post("/api/cases/{plate}/close", dependencies=OFFICER)
def case_close(plate: str):
    return {"ok": room.close_case(plate)}


@app.get("/api/hotlist")
def hotlist():
    """Plates every edge camera checks against: all active registered vehicles (+ the open case),
    and their registered colour / type for the attribute check."""
    return {"plates": room.hotlist(), "attributes": room.hotlist_attributes()}


# ---------------------------------------------------------------- criminal / vehicle registration
@app.get("/api/vehicles", dependencies=VIEWER)
def vehicles(all: bool = False):
    return db.vehicles(include_inactive=all)


@app.post("/api/vehicles", dependencies=OFFICER)
def register_vehicle(v: VehicleIn):
    try:
        return room.register_vehicle(**(v.dict() if not hasattr(v, "model_dump") else v.model_dump()))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/vehicles/{vid}/track", dependencies=OFFICER)
def track_vehicle(vid: int, add: bool = False):
    """Open a live case for a registered vehicle: the cameras' reads now drive the map for it.
    add=true tracks it alongside the cases already open."""
    v = db.vehicle(vid)
    if not v or v["status"] != "active":
        return JSONResponse({"error": "no such active vehicle"}, status_code=404)
    if not (add and room.cases):
        room.reset(room.seed)
    room.open_case(v["plate"], vehicle=v, add=add)
    state["running"] = True
    state["speed"] = 10.0
    return {"ok": True, "plate": v["plate"]}


@app.post("/api/vehicles/{vid}/close", dependencies=OFFICER)
def close_vehicle(vid: int):
    room.close_vehicle(vid)
    return {"ok": True}


@app.get("/api/vehicles/{vid}/history", dependencies=VIEWER)
def vehicle_history(vid: int):
    """Stored travel history: every sighting and every reconstructed route segment for this vehicle."""
    return {"vehicle": db.vehicle(vid), "sightings": db.sightings(vid), "routes": db.routes(vid)}


@app.get("/api/history_thumb/{sid}")
def history_thumb(sid: int):
    import base64
    t = db.sighting_thumb(sid)
    return Response(base64.b64decode(t), media_type="image/jpeg") if t else Response(status_code=404)


# ---------------------------------------------------------------- police alerts
@app.get("/api/alerts", dependencies=VIEWER)
def alerts(recipient: str | None = None):
    return db.alerts(recipient)


@app.post("/api/alerts/{aid}/ack")
def ack_alert(aid: int):
    return room.ack_alert(aid) or JSONResponse({"error": "no such alert"}, status_code=404)


@app.get("/api/units/{name}")
def unit(name: str):
    if name not in room.units:
        return JSONResponse({"error": "no such unit"}, status_code=404)
    last = next((x for x in reversed(room.sightings) if x["status"] == "accepted"), None)
    return {"unit": room.unit_view(name), "alerts": db.alerts(name, limit=20), "case": room.case,
            "last_sighting": last and {k: v for k, v in last.items() if k != "thumb"} | {"thumb": bool(last.get("thumb"))},
            "track": room.track[-10:], "t": room.t}


@app.get("/unit/{name}")
def unit_page(name: str):
    return FileResponse(STATIC / "unit.html")


@app.get("/api/audit", dependencies=VIEWER)
def audit(limit: int = 100):
    return db.audit_log(limit)


@app.post("/api/edge/register")
def edge_register(r: EdgeRegister):
    return room.register_edge(r.name, r.role, r.junction)


@app.post("/api/edge/read")
async def edge_read(request: Request):
    # the signature covers the body exactly as the node sent it, so verify the raw JSON, not the model
    body = await request.json()
    try:
        EdgeRead(**body)
    except (TypeError, ValidationError) as e:
        return JSONResponse({"error": str(e)}, status_code=422)
    res = room.edge_read(body)
    return JSONResponse(res, status_code=401) if res.get("error") == "bad signature" else res


@app.post("/api/edge/frame/{name}")
async def edge_frame(name: str, request: Request):
    frames[name] = await request.body()
    # the node's send time rides along in two headers; the control room turns it into a clock offset
    room.edge_heartbeat(name, time.time(), request.headers.get(TIME_HEADER), request.headers.get(TIME_SIG_HEADER))
    return {"ok": True}


@app.get("/api/edge/stream/{name}")
async def edge_stream(name: str):
    async def gen():
        last = None
        while True:
            f = frames.get(name)
            if f is not None and f is not last:
                last = f
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
            await asyncio.sleep(0.08)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/thumb/{kind}/{idx}")
def thumb(kind: str, idx: int):
    """Plate crop for a sighting (kind=sighting, idx=sighting id) or a camera read (kind=read, idx=read id)."""
    import base64
    src, key = (room.sightings, "id") if kind == "sighting" else (room.reads, "rid")
    for r in src:
        if r.get(key) == idx and r.get("thumb"):
            return Response(base64.b64decode(r["thumb"]), media_type="image/jpeg")
    return Response(status_code=404)


@app.post("/api/demo/pause", dependencies=OFFICER)
def demo_pause():
    state["running"] = not state["running"]
    return {"running": state["running"]}


@app.post("/api/demo/clone", dependencies=OFFICER)
def demo_clone():
    return room.inject_clone() or {"ok": False}


@app.post("/api/approve", dependencies=OFFICER)
def approve():
    room.approve()
    return {"ok": True}


@app.post("/api/reject", dependencies=OFFICER)
def reject():
    room.reject()
    return {"ok": True}


@app.post("/api/camera/{node}/{status}", dependencies=OFFICER)
def camera(node: int, status: str):
    room.set_camera(node, status == "online")
    return {"ok": True}


@app.post("/api/camera/random_offline", dependencies=OFFICER)
def camera_random_offline():
    live = [c for c, cam in room.cameras.items() if cam.live]
    if not live:
        return {"ok": False}
    # prefer a camera inside the current predicted area so the effect is visible
    snap_nodes = set()
    if room.belief:
        for r in room.belief.routes:
            snap_nodes.update(v for v, t in r if t >= room.t)
    pick = [c for c in live if c in snap_nodes] or live
    node = room.rng.choice(pick)
    room.set_camera(node, False)
    return {"ok": True, "node": node}


@app.post("/api/sighting", dependencies=OFFICER)
def sighting(s: SightingIn):
    if room.edge_key is not None:  # this manual endpoint is unsigned; with a key only edge reads count
        return JSONResponse({"error": f"{KEY_ENV} is set: send signed reads to /api/edge/read"}, status_code=403)
    return room.add_sighting(s.camera, s.t, s.plate, s.score, source="edge camera")


@app.post("/api/settings", dependencies=OFFICER)
def settings(s: Settings):
    if s.speed is not None:
        state["speed"] = max(0.5, min(30.0, s.speed))
    if s.show_truth is not None:
        state["show_truth"] = s.show_truth
    return state


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    clients.add(sock)
    try:
        while True:
            await sock.receive_text()  # keep-alive; commands go through the REST API
    except WebSocketDisconnect:
        clients.discard(sock)


async def clock():
    """Advance the control room 4 times a second and push a snapshot to every dashboard."""
    tick = 0.25
    while True:
        await asyncio.sleep(tick)
        try:
            room.check_edges(time.time())
            room.check_acks(time.time())
            room.clock_rate = state["speed"] if state["running"] and room.case else 0.0
            if state["running"] and room.case:
                room.step(tick * state["speed"])
            if clients:
                snap = room.snapshot(state["show_truth"])
                snap["running"], snap["speed"] = state["running"], state["speed"]
                for c in list(clients):
                    try:
                        await c.send_json(snap)
                    except Exception:
                        clients.discard(c)
        except Exception:
            # one bad tick must not stop the clock: without this loop every dashboard freezes (black map)
            log.exception("control-room tick failed")
