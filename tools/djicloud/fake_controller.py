"""A FAKE DJI remote controller for testing SOLGUARD's DJI link without hardware (it does not test DJI's software).

  cd engine && .venv/bin/python ../tools/djicloud/fake_controller.py [--site site-62ed] [--seconds 120]

It connects to SOLGUARD's message server with the controller account written by `make djicloud`, announces a
controller ("FAKE-RC-PLUS") with a Mavic 3E ("FAKE-M3E") the way DJI Pilot 2 does (update_topo), checks that SOLGUARD
answers, then streams the drone's telemetry (osd) several times a second: a slow loop around the site centre at 60 m,
battery going down. At the end it announces the drone gone. Prints PASS / FAIL for each step.
"""
import argparse
import json
import math
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'engine'))

GW, DRONE = 'FAKE-RC-PLUS', 'FAKE-M3E'


def centre(site: str) -> tuple[float, float]:
    from shapely.geometry import shape
    g = json.loads((ROOT / 'engine' / 'data' / 'analyses' / site / 'boundary.geojson').read_text())
    c = shape(g.get('geometry', g)).centroid
    return c.y, c.x


def main():
    import paho.mqtt.client as mqtt
    from djicloud import config
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', default='site-62ed')
    ap.add_argument('--seconds', type=float, default=120)
    a = ap.parse_args()
    m = config.load().get('mqtt') or {}
    port = int(m.get('port') or 1883)
    lat0, lon0 = centre(a.site)
    replies = []
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f'fake-pilot2-{uuid.uuid4().hex[:6]}')
    c.username_pw_set(m.get('username'), m.get('password'))
    ok = threading.Event()
    c.on_connect = lambda cl, u, f, rc, p=None: (ok.set() if not rc.is_failure else None, cl.subscribe(f'sys/product/{GW}/status_reply'))
    c.on_message = lambda cl, u, msg: replies.append((msg.topic, json.loads(msg.payload)))
    c.connect('127.0.0.1', port, 30)
    c.loop_start()
    print('1 connect to the message server as the controller account:', 'PASS' if ok.wait(10) else 'FAIL')
    if not ok.is_set():
        sys.exit(1)
    now = lambda: int(time.time() * 1000)  # noqa: E731
    topo = {'tid': str(uuid.uuid4()), 'bid': str(uuid.uuid4()), 'timestamp': now(), 'method': 'update_topo',
            'data': {'domain': '2', 'type': 144, 'sub_type': 0, 'device_secret': 'fake', 'nonce': 'fake', 'version': 1,
                     'sub_devices': [{'sn': DRONE, 'domain': '0', 'type': 77, 'sub_type': 0, 'index': 'A', 'device_secret': 'fake', 'nonce': 'fake', 'version': 1}]}}
    c.publish(f'sys/product/{GW}/status', json.dumps(topo), qos=1)
    t0 = time.time()
    while time.time() - t0 < 10 and not replies:
        time.sleep(0.2)
    good = any(t.endswith('status_reply') and (r.get('data') or {}).get('result') == 0 for t, r in replies)
    print('2 announce controller + Mavic 3E, SOLGUARD answers "result 0":', 'PASS' if good else 'FAIL (no reply)')
    print(f'3 streaming the drone over {a.site} for {a.seconds:.0f} s: open Site & Drone, choose a DJI drone, look for {DRONE}')
    k = 0
    while time.time() - t0 < a.seconds:
        ang = k * 0.02
        lat = lat0 + 0.0006 * math.sin(ang)
        lon = lon0 + 0.0009 * math.cos(ang)
        osd = {'tid': str(uuid.uuid4()), 'bid': str(uuid.uuid4()), 'timestamp': now(),
               'data': {'latitude': lat, 'longitude': lon, 'height': 60.0, 'elevation': 60.0, 'horizontal_speed': 5.0,
                        'attitude_head': (math.degrees(ang) + 90) % 360, 'mode_code': 5, 'wind_speed': 21,
                        'battery': {'capacity_percent': max(20, 95 - int(k / 20))}, 'position_state': {'gps_number': 18, 'is_fixed': 2}}}
        c.publish(f'thing/product/{DRONE}/osd', json.dumps(osd))
        c.publish(f'thing/product/{GW}/osd', json.dumps({'tid': str(uuid.uuid4()), 'bid': str(uuid.uuid4()), 'timestamp': now(),
                                                           'data': {'latitude': lat0, 'longitude': lon0, 'capacity_percent': 80}}))
        k += 1
        time.sleep(0.5)
    topo['data']['sub_devices'] = []
    topo['tid'], topo['timestamp'] = str(uuid.uuid4()), now()
    c.publish(f'sys/product/{GW}/status', json.dumps(topo), qos=1)
    time.sleep(1)
    c.loop_stop()
    c.disconnect()
    print('4 drone announced gone; done')


if __name__ == '__main__':
    main()
