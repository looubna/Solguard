"""MQTT side of the DJI link: which controllers and drones are online, and their live telemetry.

Topics (DJI Cloud API, "topic definition"):
  sys/product/{gateway}/status        update_topo: the controller (gateway) and the drone under it come online / go
                                      offline; SOLGUARD answers on .../status_reply with result 0
  thing/product/{sn}/osd              telemetry several times a second (position, height, battery, GPS, flight state)
  thing/product/{sn}/state            properties that changed
  thing/product/{gateway}/events      events; answered on .../events_reply when need_reply is 1
`handle` is a plain function (topic, payload) -> replies, so it is tested without a broker.
"""
import json
import threading
import time
import uuid

STALE_S = 10.0
MODE = {0: 'Standby', 1: 'Takeoff preparation', 2: 'Ready to take off', 3: 'Manual flight', 4: 'Automatic takeoff',
        5: 'Wayline flight', 6: 'Panorama', 7: 'Tracking', 8: 'ADS-B avoidance', 9: 'Returning home', 10: 'Automatic landing',
        11: 'Forced landing', 12: 'Three-blade landing', 13: 'Upgrading', 14: 'Not connected', 15: 'APAS',
        16: 'Virtual stick', 17: 'Live flight controls', 18: 'RTK fixing'}
# DJI product type (domain-type-subtype): the ones Pilot 2 cloud access supports (product-support.md)
PRODUCTS = {(0, 77, 0): 'Mavic 3E', (0, 77, 1): 'Mavic 3T', (0, 77, 2): 'Mavic 3M', (0, 89, 0): 'Matrice 350 RTK',
            (0, 60, 0): 'Matrice 300 RTK', (0, 67, 0): 'Matrice 30', (0, 67, 1): 'Matrice 30T'}

_lock = threading.Lock()
devices: dict[str, dict] = {}   # sn -> {kind: gateway|drone, gateway, model, online, seen, telemetry}


def _now_ms() -> int:
    return int(time.time() * 1000)


def _reply(msg: dict, data: dict) -> dict:
    return {'tid': msg.get('tid') or str(uuid.uuid4()), 'bid': msg.get('bid') or str(uuid.uuid4()), 'method': msg.get('method'),
            'timestamp': _now_ms(), 'data': data}


def handle(topic: str, payload: bytes | str) -> list[tuple[str, dict]]:
    """Update the device table from one message; return the replies to publish."""
    try:
        msg = json.loads(payload)
    except (ValueError, TypeError):
        return []
    parts = topic.split('/')
    if len(parts) < 4:
        return []
    sn, kind = parts[2], parts[3]
    now = time.time()
    with _lock:
        if parts[0] == 'sys' and kind == 'status' and msg.get('method') == 'update_topo':
            d = msg.get('data') or {}
            g = devices.setdefault(sn, {'kind': 'gateway'})
            g.update(online=True, seen=now, model=PRODUCTS.get((int(d.get('domain', 2)), d.get('type'), d.get('sub_type')), f"type {d.get('type')}"))
            subs = d.get('sub_devices') or []
            for x in devices.values():   # a drone missing from the list has gone offline
                if x.get('kind') == 'drone' and x.get('gateway') == sn:
                    x['online'] = False
            for s in subs:
                dr = devices.setdefault(s['sn'], {'kind': 'drone'})
                dr.update(gateway=sn, online=True, seen=now,
                          model=PRODUCTS.get((int(s.get('domain', 0)), s.get('type'), s.get('sub_type')), f"type {s.get('type')}"))
            g['drone'] = subs[0]['sn'] if subs else None
            return [(f'sys/product/{sn}/status_reply', _reply(msg, {'result': 0}))]
        if parts[0] == 'thing' and kind in ('osd', 'state'):
            d = msg.get('data') or {}
            dev = devices.setdefault(sn, {'kind': 'drone' if 'mode_code' in d or 'battery' in d else 'gateway'})
            dev.update(online=True, seen=now)
            tel = dev.setdefault('telemetry', {})
            for k in ('latitude', 'longitude', 'elevation', 'height', 'horizontal_speed', 'attitude_head', 'wind_speed'):
                if d.get(k) is not None:
                    tel[k] = d[k]
            if d.get('mode_code') is not None:
                tel['mode_code'] = d['mode_code']
                tel['mode'] = MODE.get(d['mode_code'], str(d['mode_code']))
            if isinstance(d.get('battery'), dict) and d['battery'].get('capacity_percent') is not None:
                tel['battery'] = d['battery']['capacity_percent']
            elif isinstance(d.get('capacity_percent'), (int, float)):
                tel['battery'] = d['capacity_percent']
            if isinstance(d.get('position_state'), dict):
                tel['satellites'] = d['position_state'].get('gps_number')
                tel['rtk'] = d['position_state'].get('is_fixed') == 2
            return []
        if parts[0] == 'thing' and kind == 'events' and msg.get('need_reply') == 1:
            return [(f'thing/product/{sn}/events_reply', _reply(msg, {'result': 0}))]
    return []


def snapshot() -> list[dict]:
    """Devices for the dashboard, with 'online' meaning heard from in the last few seconds."""
    now = time.time()
    with _lock:
        out = []
        for sn, d in devices.items():
            out.append({'sn': sn, 'kind': d.get('kind'), 'model': d.get('model'), 'gateway': d.get('gateway'),
                        'online': bool(d.get('online')) and now - d.get('seen', 0) < STALE_S,
                        'lastSeenS': round(now - d['seen'], 1) if d.get('seen') else None, 'telemetry': dict(d.get('telemetry') or {})})
        return sorted(out, key=lambda x: (x['kind'] != 'drone', x['sn']))


class Bridge:
    """The engine's MQTT client: subscribes to the device topics and answers through `handle`."""
    TOPICS = ('sys/product/+/status', 'thing/product/+/osd', 'thing/product/+/state', 'thing/product/+/events')

    def __init__(self, host: str, port: int, username: str | None, password: str | None):
        import paho.mqtt.client as mqtt
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f'solguard-engine-{uuid.uuid4().hex[:6]}')
        if username:
            self.client.username_pw_set(username, password)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.connected = False
        self.error: str | None = None
        self.host, self.port = host, port

    def _on_connect(self, client, _u, _flags, reason, _p=None):
        self.connected = not reason.is_failure
        self.error = None if self.connected else str(reason)
        for t in self.TOPICS:
            client.subscribe(t, qos=1)

    def _on_message(self, client, _u, m):
        for topic, body in handle(m.topic, m.payload):
            client.publish(topic, json.dumps(body), qos=1)

    def start(self):
        try:
            self.client.connect_async(self.host, self.port, keepalive=30)
            self.client.loop_start()
        except Exception as e:   # the message server is not running: the dashboard says so
            self.error = str(e)[:160]

    def stop(self):
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass


_bridge: Bridge | None = None


def start_bridge(cfg: dict):
    global _bridge
    m = cfg.get('mqtt') or {}
    if not m.get('engine_host') and not m.get('host'):
        return None
    host = m.get('engine_host') or m['host'].split('://')[-1].split(':')[0]
    _bridge = Bridge(host, int(m.get('port', 1883)), m.get('engine_username') or m.get('username'), m.get('engine_password') or m.get('password'))
    _bridge.start()
    return _bridge


def bridge() -> Bridge | None:
    return _bridge


def stop_bridge():
    if _bridge:
        _bridge.stop()
