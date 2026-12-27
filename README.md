# Where to Wait — re-planning police interception from sparse, uncertain ANPR sightings

[![tests](https://github.com/BhanuPrasadPalella-01/where-to-wait-anpr/actions/workflows/tests.yml/badge.svg)](https://github.com/BhanuPrasadPalella-01/where-to-wait-anpr/actions/workflows/tests.yml)

A student research prototype. Cameras read number plates; this project asks the harder question that
ANPR systems leave open: **given a few uncertain sightings of a wanted car, where should patrol units
wait so they get there first?**

Each sighting is checked for physical plausibility (catches misreads and cloned plates), updates a
particle belief over where the car can be on the road graph, and the units are re-assigned by a
greedy coverage planner. An officer confirms every step; nothing here issues stop orders.

![Interception rate vs camera coverage](reports/final_coverage.png)

## Headline results (all measured, see [`reports/RESULTS.md`](reports/RESULTS.md))

| | Result |
|---|---|
| Interception, proposed vs plan-once baseline (1,000 paired simulated chases, unseen seeds) | **+9.5 points**: 47.8% (95% CI 44.7–50.9%) vs 38.3% (35.3–41.4%), 140 wins / 45 losses, McNemar p = 1.5e-12 |
| Against a fugitive model the planner did not assume | 40.0% (35.8–44.4%) vs 34.4% (30.4–38.7%), 47 / 19 paired, p = 0.0008 |
| Cloned plate injected mid-chase | belief fooled 93.5% (89–96%) → **6%** (3–10%) with the feasibility gate |
| Greedy planner vs brute-force optimum | ≥ 0.959 (theory: ≥ 0.5), ~5 ms per plan |
| Own Dijkstra / Yen vs NetworkX | identical on 1,000 / 30 random pairs |
| Plate OCR on held-out Indian plates | 44.2% → **75.7%** exact after fine-tuning |
| Fuzzy hotlist match (BK-tree + confusion-weighted distance) | wanted cars caught 70.1% → **87.6%**, 0 innocent cars flagged (θ chosen on validation, measured once on test) |
| YOLO26n plate detector | mAP50 0.993 generic test, 0.799 on 47 real Indian photos |

Negative results are reported too: evidence from cameras that did *not* see the car gave no
measurable gain, and the 30 s re-plan timer from the original design made units thrash.
The +9.5 points come from this project's own simulator; in SUMO traffic the lead over plan-once is so far
1–2 points and not significant (143 of 200 planned chases per cell, RESULTS §9).

## Layout

```
planner/   roadgraph.py   OSM road graph, own Dijkstra (binary heap) and Yen's K-shortest paths
           fugitive.py    fugitive route models (fastest+2% wrong turns, main-road, random walk, held-out back-streets)
           belief.py      feasibility gate + particle belief (conditioning, rejuvenation, negative evidence)
           plan.py        greedy submodular interception planner + brute-force check; several suspects by severity
           simulate.py    chase simulator, baselines B0/B1/B2, ablations, parallel sweeps
           multi_sim.py   two suspects at once: severity weights, unit locks, split-fleet baseline
           reconstruct.py route reconstruction between sightings (Yen's K paths, space-time feasibility)
           sumo_graph.py  planner graph from a SUMO network
           sumo_sim.py    SUMO/TraCI replication with real traffic; resumable sweep (reports/RESULTS.md section 9)
server/    control_room.py (open cases, gate, belief, shared plan, officer approval, alerts, late-sighting replay),
           messages.py (signed, numbered edge messages), officers.py (officer tokens and roles), clocks.py (camera clock offset from heartbeats), db.py (SQLite store), app.py (FastAPI + WebSocket), static/index.html (Leaflet dashboard), static/unit.html (patrol phone)
edge/      camera_node.py (webcam / phone / video -> YOLO26n -> ByteTrack -> OCR vote -> hotlist -> control room),
           attributes.py (colour / type check), plate_length.py (reads cut at the OCR's 10 slots)
scripts/   prepare_data.py, train_plate_detector.py, eval_ocr_baseline.py, indian_plate_format.py,
           ocr_errors.py + label_audit.py + eval_ocr_errors.py (OCR error types, suspect labels),
           hotlist.py, hotlist_threshold.py, eval_hotlist.py, eval_truncation.py, read_plates.py, plot_results.py, sumo_pilot.py, multi_suspect_table.py,
           own_photos.py + finetune_own.py (fine-tune the detector on own photos, see FINETUNE.md)
tests/     test_roadgraph.py (vs NetworkX), test_planner.py (gate, belief, greedy vs exact) on the
           city map (skipped if it is missing); test_roadgraph_synthetic.py, test_planner_synthetic.py
           (the same checks on synthetic graphs, always run), test_camera_node.py (OCR vote, read backlog), test_control_room.py (cases, gate, approval,
           camera heartbeat, edge reads; runs on the synthetic grid in synthetic.py, no city map needed),
           test_db.py, test_reconstruct.py, test_control_room_records.py (registry, routes, alerts),
           test_sumo_stops.py (unit stop placement; TraCI part skips without SUMO),
           test_sumo_resume.py (resuming and locking the SUMO sweep), test_messages.py,
           test_edge_inbox.py, test_replay.py (signing, duplicates, out-of-order replay),
           test_clock_skew.py (clock offset from heartbeats, skewed nodes, forged / replayed send times),
           test_multi_case.py, test_control_room_cases.py, test_multi_sim.py (several suspects),
           test_own_city.py (study-area options, $WTW_GRAPH), test_own_photos.py (label checks, group split, report table),
           test_plate_length.py (truncation check, prefix match, fallback read),
           test_ocr_errors.py (edit scripts, error types, label audit rules),
           test_light_deps.py (tested modules import without torch / OCR / OSMnx / SUMO)
           test_app_smoke.py (end to end through the HTTP API: case, signed reads, approval, alerts, registry,
           WebSocket, Vehicle Search 404s; the real server on the synthetic grid with an in-memory store)
.github/   workflows/tests.yml: CI, the unit tests on every push (Python 3.12, requirements-test.txt)
weights/final/  plate_detector_yolo26n.pt, indian_plate_ocr.onnx (+ config)
reports/   RESULTS.md, fact_check.md, result tables and raw episode logs (.jsonl)
```

## System overview

How each part of the original design maps to the code:

| Original design | Implementation |
|---|---|
| Traffic cameras | `edge/camera_node.py` — any webcam, phone (IP Webcam / Continuity Camera) or video file |
| YOLO + ANPR (vehicle/plate detection) | YOLO26n plate detector + ByteTrack + fine-tuned Indian OCR, one read per vehicle pass |
| Detection processing server | `server/app.py` (FastAPI): camera registration, reads, video streams, WebSocket to the dashboard |
| Database | `server/db.py` (SQLite, `data/control_room.db`): registry, sightings, plate reads, reconstructed routes, alerts, audit log |
| Graph tracking engine | `planner/` — road graph from OpenStreetMap, feasibility gate, route reconstruction, particle belief |
| Police web dashboard | `server/static/index.html` — live map, camera feeds, plate-read log, route history, plan approval |
| Criminal (vehicle) registration | Registry tab: plate, case/FIR number, offence, colour, type, make, severity, officer; 28-day expiry |
| Route prediction | particle belief over three fugitive models → predicted positions; greedy plan of where units wait |
| Live vehicle tracking | sightings from real camera reads; route between sightings rebuilt with Yen's K shortest paths |
| Police alerts & notifications | station alert per sighting; unit assignment alerts on approval; patrol phone page `/unit/<name>` with Acknowledge |

### Database

SQLite file `data/control_room.db` (created on first start, not committed; `$WTW_DB` picks another file, or
`:memory:` for a throwaway store). Registered vehicles need a case
number, offence and officer, and expire after 28 days. Only hotlist hits are kept long term; plate reads
that matched nothing are deleted after a day. Every registration, decision, approval and acknowledgement
is written to the audit log (`GET /api/audit`).

### Route reconstruction

Between two accepted sightings the planner takes Yen's three shortest road paths between the cameras and
keeps those the car could have driven in the observed time (`(1 − σ)·T ≤ Δt`), ranked by how well their
travel time matches the gap. The best path is drawn solid on the map, alternatives dashed; segments are
stored per vehicle and can be replayed later from the Registry tab (**History**).

### Several suspects

More than one case can be open at once (**＋ Add case** next to the plate box, or **＋ Track alongside**
in the Registry). Each case keeps its own belief, feasibility gate and route history, and has a
severity (from the registry entry, else 3; the officer can change it in the case list). One plan covers
every case: a particle of case *c* counts severity(*c*) × its weight, so the greedy planner maximises
severity-weighted coverage (`planner/plan.py` `merge_cases`; still monotone submodular, so the ½
guarantee holds). Once the officer approves a move, that unit is locked to the case it was sent for and
is never pulled to another suspect; closing a case frees its units. Camera reads go to the case of the
matched plate; the officer's focus (the case shown in detail) does not change. Each case's predicted
positions have their own colour on the map.

### Police alerts

Approving a plan sends each moved unit an assignment alert; each accepted sighting alerts all stations;
interception or escape is broadcast to all units. Patrol units open `http://<server>:8000/unit/Unit%201`
on a phone: assignment, ETA, wanted-vehicle details with the plate photo, map, and **Acknowledge**.
An assignment not acknowledged within 30 s is flagged on the dashboard.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests                # all unit tests; city-map tests skip until the map exists
# tests only (what CI installs): .venv/bin/pip install -r requirements-test.txt
.venv/bin/python -m planner.roadgraph            # download the OSM road graph (Hyderabad; see "Your own city")
.venv/bin/python -m tests.test_roadgraph         # full-size runs on the city map, with timings
.venv/bin/python -m tests.test_planner
.venv/bin/python -m planner.simulate --name demo --coverages 0.1,0.3 --runs 50
.venv/bin/python scripts/plot_results.py demo
.venv/bin/python -m planner.multi_sim --name multi_suspect --runs 200   # two suspects, 5 methods
.venv/bin/python -m planner.multi_sim --name multi_scarce_k1_near --k 1 --max-sep 800 --methods weighted,equal --runs 200
.venv/bin/python scripts/multi_suspect_table.py reports/multi_suspect.jsonl
```

Control-room dashboard (live demo): `.venv/bin/python -m uvicorn server.app:app --port 8000`, open
http://localhost:8000, press **Start demo chase**. Sightings appear, the predicted area spreads, the
officer approves each plan, units drive to their junctions; **Inject cloned plate** shows the
feasibility gate flagging an impossible journey, **Camera offline** marks a camera blind. Real edge
cameras post signed reads to `POST /api/edge/read` (see "Edge messaging" below); `POST /api/sighting`
(`{"camera": <junction>, "plate": "...", "score": 0.93}`) is an unsigned manual entry, refused when
`WTW_EDGE_KEY` is set.

### Your own city

The default study area is 3 km around Abids, Hyderabad. To use another city, download its drivable
road network from OpenStreetMap (needs `osmnx`, in `requirements.txt`; a few MB of JSON):

```bash
.venv/bin/python -m planner.roadgraph --center 12.9716,77.5946 --radius 2500 --out data/bengaluru.json
```

`--center` is `LAT,LON` in decimal degrees, `--radius` metres around it; without `--out` the graph
replaces `data/city_graph.json`. The file records the center and radius it was built from. Then point
everything at it:

* simulator: `python -m planner.simulate --graph data/bengaluru.json ...` (also `planner.multi_sim`), or
  `--center 12.9716,77.5946 --radius 2500` to download that area into `data/city_<lat>_<lon>_<r>m.json`
  on first use and reuse it after;
* control room: `WTW_GRAPH=data/bengaluru.json .venv/bin/python -m uvicorn server.app:app --port 8000`;
  the dashboard map follows the graph. Edge nodes get their junction when they register, so restart
  them after switching city (a fixed `--junction` id belongs to the old map);
* tests: `tests.test_roadgraph` and `tests.test_planner` always use `data/city_graph.json`.

Larger radii grow the graph roughly with the area and slow the planner (3 km gives ~10,800 junctions).
`data/` is git-ignored, so maps are never committed.

### Your own plate photos

The detector was trained on foreign plates (mAP50 0.799 on real Indian photos). To adapt it to your
cameras, label a few hundred of your own photos in YOLO format, tag each as `day`, `night` or
`two_row`, and fine-tune from the shipped weights; both models are then scored per condition.
Full guide: [`FINETUNE.md`](FINETUNE.md).

```bash
.venv/bin/python -m scripts.own_photos my_photos/      # check labels, split by group -> data/own/
.venv/bin/python -m scripts.finetune_own --epochs 30   # fine-tune + shipped vs fine-tuned table
```

## Live demo

Real cameras reading real plates, no simulated chase: start the control room, then one edge node per
camera (Mac webcam, iPhone via Continuity Camera, an Android phone running "IP Webcam", or a video file):

```bash
.venv/bin/python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
.venv/bin/python -m edge.camera_node --name cam-A --source 0
.venv/bin/python -m edge.camera_node --name cam-FAR --role far --source http://PHONE_IP:8080/video
```

Each node tracks plates with ByteTrack, reads the three sharpest crops of every track, votes over the
OCR strings and fuzzy-matches the hotlist served by the control room. Every read appears in the
dashboard's read log; only hotlist matches become sightings on the map. A `--role far` camera shows the
cloned-plate check, and a camera whose stream stops for 5 s is marked blind. Reads made while the
control room is down are queued on the node and replayed. Full script and tips: [`DEMO.md`](DEMO.md).

**Colour and type check** (`edge/attributes.py`). A cloned or misread plate is often on the wrong car, so
the node also takes the dominant colour of the paintwork just above the plate (HSV histogram: unsaturated
pixels vote black / grey / white by brightness, the rest by hue) and, when the stock COCO model
`weights/yolo26n.pt` is present, the vehicle type (car, motorcycle, bus, truck) of the box holding the plate.
Both are compared with the colour and type typed in at registration (`/api/hotlist` serves them): a mismatch
multiplies the match score by 0.4, a near miss (white vs grey, van vs car) by 0.8, and an unknown on either
side leaves it unchanged — the check can only weaken a plate match, never create one. The read log shows
what the camera saw, each check (✔ / ≈ / ✘) and the score before and after.

**11-character plates** (`edge/plate_length.py`). The OCR model has 10 character slots, so DL14CTC0153 comes
back as DL14CTC015. A read that fills every slot and is either a 3-letter series with a short number or not a
legal plate is flagged. The node reads the right half of the plate again and joins the two reads where they
overlap. If that does not give a legal 11-character plate, the read log shows "⚠ check plate", the control
room logs a flag, and the hotlist matches the read as a prefix of the wanted plate. Measured on the real
crops in [`reports/RESULTS.md`](reports/RESULTS.md) §2a.

**What the OCR gets wrong** (`scripts/eval_ocr_errors.py`). Each wrong read on the held-out crops is aligned
to its label and named: 68% of the wrong test reads are substitutions only, 3 of 65 drop a character, and
the last character takes about a quarter of all edits. The same run lists crops whose label the model and
the plate format both speak against; of the 18 listed, 6 labels were wrong when checked by eye (a look-alike
typed for the real character, or a crop of another vehicle). Correcting them moves the test exact-plate
rate from 75.7% to 76.4%; the reported numbers keep the dataset's labels. Tables in
[`reports/RESULTS.md`](reports/RESULTS.md) §2b.

The **? Guided demo** button in the dashboard header walks a presenter through either a simulated chase
or the live-camera demo: each step highlights part of the page, can act for you (start, approve, inject
a clone) and waits for the real event in the live snapshot before moving on.

### Edge messaging

Every read a node sends is numbered and signed (`server/messages.py`): the node's random boot id, a
sequence number, and an HMAC-SHA256 over the canonical JSON with a key shared by the nodes and the control
room (`WTW_EDGE_KEY`, or `--key` on the node). The control room

* drops a read with a missing or wrong signature (HTTP 401; the node logs it and moves on),
* drops a read whose (camera, boot, seq) it already processed — a retry after a lost reply,
* dates each sighting by its **capture** time on the node, not its arrival time, and
* when a sighting arrives after one captured later (a queue flushed after an outage, a slow link), rolls
  the belief back to a snapshot taken before that later sighting and replays all of them in capture
  order. A verdict can change on replay (a read that looked fine may become an impossible journey once
  the earlier one is known); changes are logged, stored, and the officer gets one new plan.

While the control room is unreachable the node keeps up to 2,000 reads, dropping the oldest non-match
first. Without a key everything still works, unsigned (fine for a tabletop demo, not for a network).
**Clock skew.** A capture time is on the node's clock, which may be minutes off (a phone or a board
without NTP). Every frame a node pushes is also a heartbeat carrying the node's send time (headers
`X-Sent-At` and, with a key, `X-Sent-Sig` — an HMAC over the camera name and the time). The control room
compares it with its own receive time (`server/clocks.py`): receive − send = clock offset + network
delay, and since the delay is never negative, the smallest value over the last 30 s is the offset. That
minimum ignores slow heartbeats and replayed old ones, and the sliding window follows a clock that drifts
or is stepped. Capture times are corrected by the offset before the belief update, so two cameras whose
clocks disagree no longer produce sightings in the wrong order or an "impossible journey" that never
happened. The dashboard shows each camera's offset on its video tile and map tooltip (`clock ok`,
`clock 61.0 s ahead`), and the event log notes when a camera is more than 2 s off. A send time with a
bad signature is ignored (the frame still counts as a sign of life); a node that sends no send time is
used uncorrected, and a capture time that is still in the future is clamped to "now". The estimate is
high by the fastest heartbeat's travel time — milliseconds on a LAN.

### Officer login

Edge reads are signed, but by default anyone who can reach the server can also approve a plan, close a
case or switch a camera off. Set `WTW_OFFICERS` to give each officer a token and a role
(`server/officers.py`):

```bash
WTW_OFFICERS="SI Rao:officer:$(openssl rand -hex 16),Front desk:viewer:$(openssl rand -hex 16)" \
  .venv/bin/python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```

A **viewer** may read the registry, the alerts and the audit log. An **officer** may also approve or reject
plans, open and close cases, set severity, register and close vehicles, switch cameras and drive the demo.
Calls carry `Authorization: Bearer <token>`; a missing or unknown token gets HTTP 401 and a viewer pressing
an officer button gets 403. The dashboard asks for the token the first time a call is refused and keeps it
in that browser (`server/static/auth.js`). Every audit entry made while serving a call is stored under the
logged-in officer's name, so the log shows who approved each plan. The vehicle's "officer in charge" field
is kept as typed. With `WTW_OFFICERS` unset nothing is refused and the tabletop demo works as before.
Left open on purpose: the edge endpoints (signed with `WTW_EDGE_KEY` instead), the unit phone page and
its alert acknowledgement, the plate thumbnails, the Vehicle Search pages and the dashboard's WebSocket
feed. A real deployment also needs HTTPS, or the tokens travel in clear text.

Perception: `scripts/prepare_data.py` downloads the public datasets; `scripts/read_plates.py <images>`
runs detector + OCR end to end with the weights in `weights/final/`.

## Status

* Done: perception (detector, Indian OCR, hotlist), road graph + own algorithms, gate, belief,
  planner, chase simulator with baselines, coverage / clone / fleet-size experiments.
* Done: control-room dashboard (FastAPI + WebSocket + Leaflet) with officer approval, clone flagging,
  camera-offline handling and a demo chase.
* Done: live mode with real edge cameras (`edge/camera_node.py`, [`DEMO.md`](DEMO.md)).
* Done: pytest tests for the control room on a synthetic grid graph.
* Done: graph-free Dijkstra/Yen and greedy-vs-exact tests; city-map tests skip when the map is missing.
* Done: GitHub Actions CI running the unit tests on every push (CPU only, no downloads).
* Done: SUMO replication runs without TraCI errors; 160-episode pilot in normal and peak traffic.
* Done: signed, numbered edge messages; duplicates dropped; late sightings replayed by capture time.
* Done: several suspects at once — severity-weighted shared plan, units locked to their case,
  dashboard case list; two-suspect simulator experiment (reports/RESULTS.md section 10).
* Done: any city — `--center/--radius` for the road graph and simulators, `$WTW_GRAPH` for the
  control room.
* Done: fine-tuning the plate detector on own photos — label checks, group split, per-condition
  (day / night / two_row) shipped-vs-fine-tuned evaluation ([`FINETUNE.md`](FINETUNE.md)).
* Done: colour and vehicle-type check on the edge node; hotlist θ chosen on the validation split.
* Done: 11-character plates — truncation check, fallback read of the plate's right half, prefix match.
* Done: OCR error analysis (error types, confusion pairs) and label audit on the held-out crops.
* Done: clock-skew handling — per-camera clock offset from signed heartbeats, capture times corrected.
* Done: end-to-end smoke test of the HTTP API on the synthetic grid, in CI.
* Done: officer login — per-officer tokens with viewer / officer roles, officer names in the audit log.
* Done: severity weights under unit scarcity (1–3 units, crimes within 800 m) — no measurable gain; RESULTS §10a.
* Done: 95% Wilson intervals and paired McNemar tests on the planner tables (RESULTS §6–10), from the
  saved episode logs by `scripts/result_intervals.py`; full table in `reports/intervals.md`.
* In progress: larger SUMO replication, resumable in chunks, 143 of 200 chases per cell. So far the planner
  beats checkpoints and chasing but shows no measurable gain over planning once (27% vs 25% normal,
  24% vs 22% peak); RESULTS §9.
* Next: see [`ROADMAP.md`](ROADMAP.md) — finish that replication, then traffic-aware unit travel times.

## Data and ethics

Datasets are not redistributed: Roboflow licence-plate set (CC BY 4.0), Datacluster Indian plates
(CC BY-NC-ND 4.0, test only), zenitsu09 Indian plate crops (licence not stated). The design keeps a
human officer in the loop, alerts only above a confidence threshold, and keeps only hotlist hits —
see the Aurora (2020) wrongful-stop case in `reports/fact_check.md`.

## Licence

AGPL-3.0 (required by Ultralytics YOLO, which this project uses).
