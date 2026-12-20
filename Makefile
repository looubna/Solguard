.PHONY: install dev engine web test webodm webodm-stop up down sitl sitl-stop a1 djicloud djicloud-stop

install:
	cd engine && uv venv -p 3.11 .venv && uv pip install -p .venv -r requirements.txt
	cd web && npm install

engine:
	cd engine && .venv/bin/uvicorn heatsim.api:app --port 8000 --timeout-graceful-shutdown 10

web:
	cd web && npm run dev

# engine + web together; Ctrl-C stops both
dev:
	@trap 'kill 0' INT TERM; \
	(cd engine && .venv/bin/uvicorn heatsim.api:app --port 8000 --timeout-graceful-shutdown 10) & \
	(cd web && npm run dev) & \
	wait

test:
	cd engine && .venv/bin/python -m pytest -q tests
	cd web && npx vitest run

# SOLGUARD-Bench: check every task, run the system and the simple systems on the dev group, write the report card
# (docs/bench/<version>/report_card.html). SPLIT=test for the final-test group (only before a release).
SPLIT ?= dev
bench:
	cd engine && .venv/bin/python -m bench check
	cd engine && .venv/bin/python -m bench run --split $(SPLIT)
	cd engine && .venv/bin/python -m bench card

# WebODM (photos -> orthophoto, DSM/DTM, point cloud, 3D model) on http://localhost:8080; Docker Desktop must be running.
# Its processing node is the NodeODM container (host.docker.internal:3000).
webodm:
	docker start heatsim-nodeodm 2>/dev/null || docker run -d --name heatsim-nodeodm -p 3000:3000 opendronemap/nodeodm:latest
	tools/WebODM/webodm.sh start --default-nodes 0 --port 8080 --detached

webodm-stop:
	tools/WebODM/webodm.sh stop
	docker stop heatsim-nodeodm

# Everything in containers (dashboard on http://localhost:8090); the same compose.yaml runs on a cloud server.
# Stops the separately started WebODM first: both use the same WebODM data volumes.
up:
	-tools/WebODM/webodm.sh stop
	-docker stop heatsim-nodeodm
	docker compose up -d --build

down:
	docker compose down

station-link:  ## public HTTPS link for the weather stations (only /s/<code> is exposed; needs: brew install cloudflared)
	tools/station_link.sh

# Drone simulator for testing the live drone link (Site & Drone > Drone > Connect > Simulator): ArduPilot's official
# ArduCopter SITL (firmware.ardupilot.org, Copter stable, x86-64 Linux, a single static file) in a tiny container,
# listening on 127.0.0.1:5760, from default settings each start (-w: a saved setting would override the camera).
# SITL_HOME = lat,lon,altitude(m),heading: put it on your site (default: July replay site).
SITL_VERSION ?= stable
SITL_HOME ?= 46.55179,6.5723,485,0
sitl:
	@mkdir -p engine/data/sitl/run
	@test -x engine/data/sitl/arducopter || curl -fL -o engine/data/sitl/arducopter https://firmware.ardupilot.org/Copter/$(SITL_VERSION)/SITL_x86_64_linux_gnu/arducopter
	@chmod +x engine/data/sitl/arducopter
	@test -f engine/data/sitl/copter.parm || curl -fL -o engine/data/sitl/copter.parm https://raw.githubusercontent.com/ArduPilot/ardupilot/master/Tools/autotest/default_params/copter.parm
	-docker rm -f solguard-sitl >/dev/null 2>&1
	docker run -d --name solguard-sitl --platform linux/amd64 -p 127.0.0.1:5760:5760 -v "$(CURDIR)/engine/data/sitl:/sitl" \
		-v "$(CURDIR)/engine/flight:/solguard:ro" -w /sitl/run \
		busybox:1.36 /sitl/arducopter --model quad --home $(SITL_HOME) --defaults /sitl/copter.parm,/solguard/sitl_camera.parm -I0 -w
	@echo "Simulator starting on tcp:127.0.0.1:5760 (about 30 s until it is ready to arm)."

sitl-stop:
	-docker rm -f solguard-sitl

# Test A1 (Simulator Flight & Mission Execution): plans, approves and flies the A1 mission on a separate simulator
# (port 5770), checks it independently and writes docs/tests/A1/run-<time>/a1_report.json. Needs Docker.
a1:
	@test -x engine/data/sitl/arducopter || $(MAKE) sitl sitl-stop
	cd engine && .venv/bin/python ../tools/a1/run_a1.py

# DJI Pilot 2 link (engine/djicloud): message server (Mosquitto) + photo store (SeaweedFS) on this computer.
# Writes random passwords into deploy/djicloud/.secrets and engine/data/djicloud.json (owner-only); you add the DJI
# App ID, Key and License to that file. Then restart the engine and enter http://<this computer>:8000/pilot/ in
# DJI Pilot 2 > Cloud Service > Open Platform.
djicloud:
	cd engine && .venv/bin/python -m djicloud.setup files
	docker run --rm -v "$(CURDIR)/deploy/djicloud/.secrets:/s" eclipse-mosquitto:2.0.22 \
		sh -c 'cp /s/mqtt-users /s/passwd && mosquitto_passwd -U /s/passwd && chmod 644 /s/passwd'
	mkdir -p engine/data/djicloud/store
	docker compose -f deploy/djicloud/compose.yml up -d
	cd engine && .venv/bin/python -m djicloud.setup bucket
	@echo "Now restart the engine so it listens to the message server."

djicloud-stop:
	docker compose -f deploy/djicloud/compose.yml down
