# Roadmap

Work queue for the project, top to bottom. Each item is sized for about five commits.
Mark an item `[x]` when it is done and add the date.

## Live demo
- [x] (2026-10-17) **Live-mode release** — commit the finished live-camera work: `edge/camera_node.py`
      (video → YOLO26n plates → ByteTrack → OCR vote → hotlist → control room), `DEMO.md`,
      a README "Live demo" section, this roadmap, and `.claude/` in `.gitignore`.
- [x] (2026-10-26) **Vehicle Search release** — commit the finished (uncommitted) Vehicle Search work: `/search` page
      (four camera players, follow-cam, real-map route, check answer) and `/vehicles` page (every vehicle,
      cameras passed, traffic flow, routes); `server/search.py`, `server/ground.py` (camera calibration →
      ground paths, learned roundabout exits), endpoints in `server/app.py`, dashboard link,
      `scripts/roundabout_web_video.py`, `cameratransform` in requirements, `tests/test_search.py`, and the
      results section in `reports/roundabout/README.md`.
- [x] (2026-10-27) **Guided demo** — commit the finished (uncommitted) "? Guided demo" pop-up tour in `server/static/index.html`
      (simulated-chase and live-camera tracks that run the dashboard and wait for real events) and the
      control-room clock fix in `server/app.py` (a failing tick is logged instead of silently stopping every
      dashboard update — the cause of the black map). Split into five commits: clock fix; tour styles and
      markup; simulated-chase steps; live-camera steps; README/DEMO.md mention + this roadmap entry.

## Reliability
- [x] (2026-10-18) **Control-room tests** — pytest tests for `server/control_room.py`: live case opening, first
      sighting starts the belief, feasibility gate flags an impossible journey, officer approval
      moves units, camera heartbeat timeout marks a camera blind, edge read with/without a hotlist
      match. Build a tiny synthetic graph so tests do not need the downloaded city map.
- [x] (2026-10-19) **Graph-free test fixtures** — make `tests/test_roadgraph.py` and `tests/test_planner.py` skip
      cleanly (pytest.skip) when `data/city_graph.json` is missing, and add synthetic-graph versions
      of the Dijkstra/Yen/greedy checks that always run.
- [x] (2026-10-20) **Continuous integration** — GitHub Actions workflow running the graph-free tests on push
      (Python 3.12, CPU only, no model downloads); README badge.

## Experiments
- [x] (2026-10-21) **SUMO replication fix** — fix `planner/sumo_sim.py` (TraCI "End position on lane must be after
      start position" when setting a stop on very short edges / when the vehicle is already past the
      stop position); add a pilot run script; record results in `reports/RESULTS.md`.
- [x] (2026-10-22) **Messaging layer** — signed (HMAC), numbered sighting messages between edge and control room;
      duplicate drop by (camera, seq); out-of-order sightings replayed by capture time (belief
      snapshot + rollback); queue on the edge while the server is down; tests.
- [x] (2026-10-24) **Multiple suspects** — several active cases with officer-set severity weights; greedy plan
      maximises severity-weighted coverage; one unit never pulled between cases; simulator
      experiment and dashboard support.
- [x] (2026-10-24) **Your own city** — `--center LAT,LON --radius M` options for `planner.roadgraph` and the
      simulator; document how to switch city; regenerate nothing large into git.

## Perception
- [x] (2026-10-25) **Fine-tune on own photos** — script and guide to label own plate photos (YOLO format) and
      fine-tune the plate detector from `weights/final/plate_detector_yolo26n.pt`; per-condition
      evaluation (day / night / two-row) report template.
- [x] (2026-10-28) **Colour and type check** — dominant-colour (HSV histogram) and vehicle-type attributes on the
      edge node; mismatch lowers the match score; shown in the read log.
- [x] (2026-11-07) **Validation-split threshold** — `scripts/eval_hotlist.py` currently reads θ off the test set. Add a
      `--split val|test` option; choose θ on `data/indian_ocr/val.csv` (highest wanted-car recall with
      0% innocent cars flagged), freeze it, then measure once on the test split. Tests for the threshold
      choice on a small synthetic score table; update section 3 of `reports/RESULTS.md` with the new
      val/test table and the frozen θ; README headline if the number changes.
- [x] (2026-11-14) **11-character plates** — the OCR model has 10 character slots and 0.5% of Indian plates have 11
      (`reports/RESULTS.md` §2). Detect likely-truncated reads (format check against
      `scripts/indian_plate_format.py`, plate aspect / crop width), then either try a fallback read or flag
      the read for manual review in the read log; hotlist matching treats a flagged read as a prefix match.
      Tests on synthetic reads; a short results note. No retraining.
- [x] (2026-11-15) **OCR error analysis and label audit** — script that breaks the held-out OCR errors down by type
      (dropped last character, substitution by confusion pair, insertion) and lists suspect source labels
      (e.g. MH47AV6753) where the model and the format check both disagree with the label. Results table in
      `reports/RESULTS.md` from an actual run; README note.

## Reliability (continued)
- [x] (2026-11-16) **Clock-skew handling** — the README assumes node clocks are roughly in sync (NTP) and only clamps a
      future capture time to "now". Estimate each camera's clock offset from its heartbeats (server receive
      time vs. node send time, smoothed), correct sighting capture times before the belief update, show the
      offset on the dashboard camera list. Tests with deliberately skewed nodes; README update.
- [x] (2026-11-17) **End-to-end smoke test in CI** — FastAPI `TestClient` test on the synthetic graph: open a case, send
      signed sightings, approve a plan, query the `/search` endpoints. Runs in the existing graph-free
      GitHub Actions job (no model or map downloads).

## Security
- [x] (2026-12-18) **Officer login and roles** — the officer endpoints in `server/app.py` (approve / reject, open and close
      cases, severity, registry, camera on/off, audit log) accept any caller; only edge reads are signed. Add
      per-officer tokens (`$WTW_OFFICERS`, read-only viewer vs. officer), record the officer's name in every
      audit entry, keep the tabletop demo working with no tokens set. Tests for refused and allowed calls in
      the smoke-test style; README update. Also drop the deprecated `on_event` startup hook for a lifespan
      handler and fix the stale "Next" line in the README status.

## Experiments (continued)
- [x] (2026-12-19) **Severity weights under unit scarcity** — `reports/RESULTS.md` §10 found no gain from severity weights
      with 4 units and far-apart crimes. Add `planner.multi_sim` options for the unit count and the distance
      between the two crimes; run 1–3 units with nearby crimes (paired seeds, runs under ~15 min each);
      record the table and McNemar tests in §10 whatever the result, and update "Still to do".
- [x] (2026-12-20) **Confidence intervals on the headline results** — one script that reads the saved `.jsonl` episode
      logs and adds Wilson 95% intervals and paired tests to the tables in `reports/RESULTS.md` §6–10 and the
      README headline; no new simulations. Tests for the interval and McNemar code on small known cases.
- [ ] **SUMO replication, larger** — the §9 pilot has 20 chases per cell. Make `scripts/sumo_pilot.py`
      resumable (append to the `.jsonl`, skip finished seeds) so the run grows towards ~200 chases per cell
      in chunks under the 15-minute limit; report the running table with intervals at each step.
      Progress (2026-12-27): resumable, locked sweep done; 143 of 200 chases per cell. Left: repeat
      `--runs 200 --demands normal,peak --minutes 12` until 200, then update §9 and the README.
- [ ] **Traffic-aware unit travel times** — SUMO shows units slowed by traffic the planner does not model.
      Add a congestion factor (per road class, or fitted from the SUMO pilot) to unit arrival times in the
      planner; compare interception with and without it in the own simulator and the SUMO pilot; results
      note in `reports/RESULTS.md`.
