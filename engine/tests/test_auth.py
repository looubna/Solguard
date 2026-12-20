"""Logins and roles with real sign-ins (heatsim/auth.py): who may see and change what, per site."""
import json

import pytest
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from heatsim import analysis_api, auth
from heatsim.api import app

pytestmark = pytest.mark.real_auth
PW = 'a-long-test-password'


@pytest.fixture
def site(tmp_path, monkeypatch):
    root = tmp_path / 'analyses'
    monkeypatch.setattr(analysis_api, 'ROOT', root)
    for s in ('site-1', 'site-2'):
        (root / s).mkdir(parents=True)
        (root / s / 'analysis.json').write_text(json.dumps({'id': s, 'name': s, 'date': '2026-07-10'}))
        (root / s / 'crew.json').write_text(json.dumps([{'id': 'W01', 'name': 'Ana', 'hrRest': 62, 'hrHigh': 150,
                                                        'hrUnreliable': True, 'consent': True}]))
    return root


def user(email, sites=None):
    u, _ = auth.create_user(email, email.split('@')[0], sites=sites or {})
    us = auth.users()
    for x in us:
        if x['id'] == u['id']:
            x['password'], x['mustChange'] = auth.hash_password(PW), False
            if auth.needs_code(x):
                x['totp'] = auth.new_totp_secret()
    auth.save_users(us)
    return next(x for x in us if x['id'] == u['id'])


def signed_in(u) -> TestClient:
    c = TestClient(app)
    body = {'email': u['email'], 'password': PW}
    if u.get('totp'):
        body['code'] = auth.totp(u['totp'])
    assert c.post('/auth/login', json=body).status_code == 200
    return c


def _routes(rs):
    for r in rs:  # included routers are nested in this FastAPI version
        if isinstance(r, (APIRoute, APIWebSocketRoute)):
            yield r
        elif hasattr(r, 'original_router'):
            yield from _routes(r.original_router.routes)


def test_every_route_has_an_access_rule():
    routes = list(_routes(app.routes))
    missing = [(m, r.path) for r in routes for m in (['WS'] if isinstance(r, APIWebSocketRoute) else sorted(r.methods - {'HEAD'}))
               if (m, r.path) not in auth.ROUTES]
    assert len(routes) > 80 and missing == []


def test_nothing_without_signing_in(site):
    c = TestClient(app)
    assert c.get('/health').status_code == 200
    assert c.get('/analyses').status_code == 401 and c.get('/analyses/site-1/crew').status_code == 401
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect('/analyses/site-1/stations/live') as ws:
            ws.receive_json()


def test_supervisor_runs_the_site_but_never_sees_health_values(site):
    c = signed_in(user('sup@x.qa', {'site-1': 'supervisor'}))
    assert [a['id'] for a in c.get('/analyses').json()] == ['site-1']                  # only their site
    crew = c.get('/analyses/site-1/crew').json()
    assert crew[0]['name'] == 'Ana' and not set(auth.MEDICAL_FIELDS) & set(crew[0])     # no medical fields
    assert c.get('/analyses/site-1/workers', params={'detail': 'true'}).status_code == 403
    assert c.put('/analyses/site-1/heat-rules', json={'country': 'qatar'}).status_code == 200
    assert c.post('/analyses/site-1/workers/events', json={'worker': 'W01', 'kind': 'done'}).status_code == 404  # allowed; no data yet
    assert c.get('/analyses/site-2/crew').status_code == 403                            # not their site
    r = c.put('/analyses/site-1/crew', json={'id': 'W01', 'name': 'Ana R.', 'hrRest': 90, 'hrUnreliable': False, 'consent': True})
    stored = json.loads((site / 'site-1' / 'crew.json').read_text())[0]
    assert r.status_code == 200 and stored['name'] == 'Ana R.' and stored['hrRest'] == 62 and stored['hrUnreliable'] is True


def test_supervisors_add_supervisors_only(site):
    c = signed_in(user('sup@x.qa', {'site-1': 'supervisor'}))
    ok = c.post('/auth/users', json={'email': 'crew@x.qa', 'name': 'Crew lead', 'sites': {'site-1': 'supervisor'}})
    assert ok.status_code == 200 and ok.json()['tempPassword']
    assert c.post('/auth/users', json={'email': 'me2@x.qa', 'name': 'Me', 'sites': {'site-1': 'medical'}}).status_code == 403
    assert c.post('/auth/users', json={'email': 'far@x.qa', 'name': 'Far', 'sites': {'site-2': 'supervisor'}}).status_code == 403
    nurse = user('nurse@x.qa', {'site-1': 'medical'})
    assert c.post(f'/auth/users/{nurse["id"]}/reset').status_code == 403                # cannot touch a medical account
    me = next(u for u in c.get('/auth/users').json() if u['email'] == 'sup@x.qa')
    assert c.put(f'/auth/users/{me["id"]}', json={'sites': {'site-1': 'medical'}}).status_code == 403  # nor make themselves medical


def test_medical_sets_medical_fields_only_with_a_code_and_is_audited(site):
    m = user('nurse@x.qa', {'site-1': 'medical'})
    c = TestClient(app)
    assert c.post('/auth/login', json={'email': m['email'], 'password': PW}).status_code == 428      # code needed
    assert c.post('/auth/login', json={'email': m['email'], 'password': PW, 'code': '000000'}).status_code == 401
    c = signed_in(m)
    assert c.get('/analyses/site-1/crew').json()[0]['hrRest'] == 62
    r = c.put('/analyses/site-1/crew', json={'id': 'W01', 'name': 'changed', 'hrRest': 58, 'hrHigh': 150, 'hrUnreliable': True, 'consent': True})
    stored = json.loads((site / 'site-1' / 'crew.json').read_text())[0]
    assert r.status_code == 200 and stored['hrRest'] == 58 and stored['name'] == 'Ana'   # medical fields only
    assert c.put('/analyses/site-1/crew', json={'id': 'W99', 'name': 'New', 'consent': True}).status_code == 403
    assert c.get('/analyses/site-1/workers', params={'detail': 'true'}).status_code == 404  # allowed; no data yet
    log = c.get('/analyses/site-1/audit').json()
    changed = next(e for e in log if e['event'] == 'medical_fields_changed')
    assert changed['fields'] == ['hrRest'] and '58' not in json.dumps({k: v for k, v in changed.items() if k != 'at'})   # which field, never the value (the time stamp may contain 58)
    assert any(e['event'] == 'health_view' and e['by'] == 'nurse@x.qa' for e in log)
    assert c.put('/analyses/site-1/heat-rules', json={'country': 'qatar'}).status_code == 403
    r = c.post('/auth/users', json={'email': 'doc@x.qa', 'name': 'Doctor', 'sites': {'site-1': 'medical'}})
    assert r.status_code == 200 and r.json()['totpUri'].startswith('otpauth://')       # medical staff add medical staff
    assert c.post('/auth/users', json={'email': 's2@x.qa', 'name': 'S', 'sites': {'site-1': 'supervisor'}}).status_code == 403
    sup = signed_in(user('sup@x.qa', {'site-1': 'supervisor'}))
    assert not any(e['event'] in ('health_view', 'medical_fields_changed') for e in sup.get('/analyses/site-1/audit').json())


def test_earlier_accounts_read_as_two_roles(site):
    auth.save_users([{'id': 'a', 'email': 'old@x.qa', 'name': 'Old admin', 'admin': True, 'sites': {}, 'password': ''},
                     {'id': 'b', 'email': 'hse@x.qa', 'name': 'HSE', 'sites': {'site-1': 'safety'}, 'password': ''}])
    us = {u['email']: u['sites'] for u in auth.users()}
    assert us == {'old@x.qa': {'*': 'supervisor'}, 'hse@x.qa': {'site-1': 'supervisor'}}


def test_temporary_password_must_be_changed_first(site):
    u, pw = auth.create_user('first@x.qa', 'First', sites={'site-1': 'supervisor'})
    c = TestClient(app)
    assert c.post('/auth/login', json={'email': u['email'], 'password': pw}).status_code == 200
    assert c.get('/analyses/site-1/crew').status_code == 403
    assert c.post('/auth/password', json={'current': pw, 'new': 'short'}).status_code == 422
    assert c.post('/auth/password', json={'current': pw, 'new': PW}).status_code == 200
    assert c.get('/analyses/site-1/crew').status_code == 200


def test_wrong_passwords_lock_the_account_for_a_while(site):
    u = user('lock@x.qa', {'site-1': 'supervisor'})
    c = TestClient(app)
    for _ in range(auth.MAX_FAILS):
        assert c.post('/auth/login', json={'email': u['email'], 'password': 'nope'}).status_code == 401
    assert c.post('/auth/login', json={'email': u['email'], 'password': PW}).status_code == 423
    auth._fails.clear()


def test_logout_ends_the_session(site):
    c = signed_in(user('out@x.qa', {'site-1': 'supervisor'}))
    assert c.post('/auth/logout').status_code == 200
    assert c.get('/analyses').status_code == 401


# ---------------- medical staff: request access with a licence; national digital identity (simulated)

from heatsim import national_id as nid  # noqa: E402

REQ = {'name': 'Mariam Nurse', 'email': 'mariam@clinic.ae', 'authority': 'DOH', 'licence': 'GN-12345', 'expiry': '2027-05-01', 'privacy': True}
UAEPASS_INFO = {'uuid': 'uae-1', 'userType': 'SOP3', 'fullnameEN': 'Mariam Al Nurse', 'email': 'mariam@clinic.ae',
                'idn': '784-1990-1234567-1', 'mobile': '971500000000', 'nationalityEN': 'ARE', 'gender': 'Female'}


def fake_national(monkeypatch, info=UAEPASS_INFO):
    monkeypatch.setattr(nid, 'exchange_code', lambda key, code: 'token')
    monkeypatch.setattr(nid, 'userinfo', lambda key, tok: dict(info))


def through(c: TestClient, key: str, intent: str, host: str = 'https://stg-id.uaepass.ae/idshub/authorize?') -> str:
    start = c.get(f'/auth/national/{key}/start', params={'intent': intent}, follow_redirects=False)
    assert start.status_code == 307 and start.headers['location'].startswith(host)
    state = start.headers['location'].split('state=')[1].split('&')[0]
    return c.get(f'/auth/national/{key}/callback', params={'state': state, 'code': 'abc'}, follow_redirects=False).headers['location']


def test_a_request_sees_nothing_until_a_medical_colleague_checks_the_licence(site):
    c = TestClient(app)
    assert c.post('/auth/requests', json={**REQ, 'privacy': False}).status_code == 400
    assert c.post('/auth/requests', json=REQ).status_code == 200
    assert c.post('/auth/login', json={'email': REQ['email'], 'password': 'x'}).status_code == 401   # no account yet
    sup = signed_in(user('sup@x.qa', {'site-1': 'supervisor'}))
    assert sup.get('/auth/requests').status_code == 403                                  # supervisors never see requests
    nurse = signed_in(user('nurse@x.qa', {'site-1': 'medical'}))
    rid = nurse.get('/auth/requests').json()[0]['id']
    assert nurse.post(f'/auth/requests/{rid}/approve', json={'site': 'site-1', 'checked': False}).status_code == 400
    assert nurse.post(f'/auth/requests/{rid}/approve', json={'site': 'site-2', 'checked': True}).status_code == 403
    r = nurse.post(f'/auth/requests/{rid}/approve', json={'site': 'site-1', 'checked': True})
    assert r.status_code == 200 and r.json()['tempPassword'] and r.json()['totpUri']
    new = next(u for u in auth.users() if u['email'] == REQ['email'])
    assert new['sites'] == {'site-1': 'medical'} and new['licence']['number'] == 'GN-12345' and new['licence']['checkedBy'] == 'nurse@x.qa'
    assert auth.requests() == []


def test_a_refused_request_is_deleted(site):
    TestClient(app).post('/auth/requests', json=REQ)
    nurse = signed_in(user('nurse@x.qa', {'site-1': 'medical'}))
    rid = nurse.get('/auth/requests').json()[0]['id']
    assert nurse.post(f'/auth/requests/{rid}/reject').status_code == 200
    assert auth.requests() == [] and 'GN-12345' not in (auth.DIR / 'audit.jsonl').read_text()


def test_uaepass_request_keeps_no_emirates_id_and_signs_in_after_approval(site, monkeypatch):
    fake_national(monkeypatch)
    c = TestClient(app)
    assert '/?request=1' in through(c, 'uaepass', 'request')
    ident = c.get('/auth/national/identity').json()
    assert ident['verified'] and ident['name'] == 'Mariam Al Nurse' and ident['provider'] == 'UAE PASS' and 'id' not in ident
    assert c.post('/auth/requests', json=REQ).json()['verifiedBy'] == 'UAE PASS'
    stored = json.dumps(auth.requests())
    assert '784-1990' not in stored and '971500000000' not in stored and 'Female' not in stored   # minimal data only
    nurse = signed_in(user('nurse@x.qa', {'site-1': 'medical'}))
    req = nurse.get('/auth/requests').json()[0]
    assert req['verifiedBy'] == {'name': 'UAE PASS', 'level': 'verified in person by biometrics'}
    r = nurse.post(f'/auth/requests/{req["id"]}/approve', json={'site': 'site-1', 'checked': True}).json()
    assert 'tempPassword' not in r                                                       # signs in with UAE PASS instead
    c2 = TestClient(app)
    assert '/?signed=1' in through(c2, 'uaepass', 'login')
    assert c2.get('/auth/me').json()['email'] == REQ['email']
    assert '784-1990' not in (auth.DIR / 'users.json').read_text()


def test_uaepass_basic_accounts_are_not_accepted(site, monkeypatch):
    fake_national(monkeypatch, {**UAEPASS_INFO, 'userType': 'SOP1'})
    assert '/?national=basic' in through(TestClient(app), 'uaepass', 'request')


def test_another_country_switches_on_by_configuration(site, monkeypatch):
    listing = {p['key']: p for p in TestClient(app).get('/auth/national').json()}
    assert listing['uaepass']['available'] and not listing['nafath']['available'] and listing['kmid']['kind'] == 'paci-sdk'
    assert TestClient(app).get('/auth/national/nafath/start', follow_redirects=False).status_code == 503
    for k, v in {'CLIENT_ID': 'solguard', 'CLIENT_SECRET': 's', 'AUTHORIZE': 'https://idp.example.sa/authorize',
                 'TOKEN': 'https://idp.example.sa/token', 'USERINFO': 'https://idp.example.sa/userinfo'}.items():
        monkeypatch.setenv(f'NATIONALID_NAFATH_{k}', v)
    fake_national(monkeypatch, {'sub': 'sa-7', 'name': 'Noura Nurse', 'email': 'noura@clinic.sa', 'nationalId': '1012345678'})
    c = TestClient(app)
    assert '/?request=1' in through(c, 'nafath', 'request', host='https://idp.example.sa/authorize?')
    assert c.post('/auth/requests', json={**REQ, 'email': 'noura@clinic.sa', 'authority': 'SCFHS'}).json()['verifiedBy'] == 'Nafath'
    assert '1012345678' not in json.dumps(auth.requests())                              # no national ID number kept
    assert TestClient(app).get('/auth/national/kmid/start', follow_redirects=False).status_code == 503


def test_acclimatization_heart_rate_trend_is_medical_only(site):
    import datetime as dt
    today = dt.date.today()
    days = {(today - dt.timedelta(days=k)).isoformat(): {'present': True, 'heatMin': 200, 'heatMinMeasured': 200,
                                                         'hrWork': {'28|300-400W': {'median': 120 + 3 * k, 'n': 40}}}
            for k in range(1, 6)}
    (site / 'site-1' / 'worker_days.json').write_text(json.dumps({'W01': days}))
    (site / 'site-1' / 'crew.json').write_text(json.dumps([{'id': 'W01', 'name': 'Ana', 'consent': True}]))
    sup = signed_in(user('sup@x.qa', {'site-1': 'supervisor'}))
    a = sup.get('/analyses/site-1/acclimatization').json()['workers']['W01']
    assert a['physiology'] is None and a['limit'] == 'RAL' and 'bpm' not in json.dumps(a) and '120' not in json.dumps(a['history'])
    med = signed_in(user('nurse@x.qa', {'site-1': 'medical'}))
    m = med.get('/analyses/site-1/acclimatization').json()['workers']['W01']
    assert m['physiology']['trend'] == 'improving' and m['physiology']['first'] == 135  # oldest day first
    # the supervisor may make the status stricter (never less strict)
    r = sup.put('/analyses/site-1/crew', json={'id': 'W01', 'name': 'Ana', 'heatHoldBack': True, 'consent': True})
    assert r.status_code == 200 and json.loads((site / 'site-1' / 'crew.json').read_text())[0]['heatHoldBack'] is True
