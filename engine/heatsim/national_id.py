"""National digital identities for medical staff: prove who the person is (the licence check in heatsim/auth.py
proves they may see health data). One connector for the Gulf systems that use the standard OAuth 2.0 / OpenID Connect
authorization-code sign-in; each country is a configuration, and its button appears only when switched on.

  uaepass   UAE PASS (UAE)            built in: public test environment with the published proof-of-concept credentials
                                      (UAEPASS_ENV=staging, default); production after SOLGUARD's UAE onboarding
  ekey      eKey 2.0 / eKey for Business (Bahrain, iGA)      configuration once SOLGUARD is registered with iGA
  nafath    Nafath (Saudi Arabia, SDAIA National Information Center)   configuration after the SDAIA agreement
  theqa     THEQA (Oman, Oman National CERT)                 configuration once subscribed as a service provider
  tawtheeq  Tawtheeq (Qatar, National Authentication System) configuration when open to private companies
  kmid      Kuwait Mobile ID / Hawyti (PACI)                 QR / push through PACI's own kit, not OpenID: needs its own
                                                             adapter after PACI's written approval (listed, not switchable)

Switching a country on (production credentials from that authority), environment variables per provider P:
  NATIONALID_<P>_CLIENT_ID, NATIONALID_<P>_CLIENT_SECRET, and either NATIONALID_<P>_DISCOVERY (the OpenID
  configuration address) or NATIONALID_<P>_AUTHORIZE / _TOKEN / _USERINFO; optional NATIONALID_<P>_SCOPE,
  NATIONALID_<P>_LEVEL_CLAIM and NATIONALID_<P>_ACCEPTED (comma-separated levels accepted for medical access).
The return address is NATIONALID_REDIRECT_BASE (default http://localhost:8000/auth/national) + '/<provider>/callback'.

Privacy (data minimisation, every country): kept only the system's stable user id (to recognise the person next time),
the verification level and the name and email; national ID numbers, phone numbers, nationality, gender, photos and
face data are not stored, whatever the system sends.
"""
import os
import secrets
import time
from urllib.parse import urlencode

import httpx

ENV_UAE = os.environ.get('UAEPASS_ENV', 'staging')
WEB = os.environ.get('SOLGUARD_WEB_URL', 'http://localhost:5173')
REDIRECT_BASE = os.environ.get('NATIONALID_REDIRECT_BASE', 'http://localhost:8000/auth/national')
STATE_S, IDENTITY_S = 600, 1800

_uae_host = 'https://stg-id.uaepass.ae' if ENV_UAE == 'staging' else 'https://id.uaepass.ae'
PROVIDERS: dict[str, dict] = {
    'uaepass': {'name': 'UAE PASS', 'country': 'UAE', 'kind': 'oidc', 'env': ENV_UAE,
                'authorize': f'{_uae_host}/idshub/authorize', 'token': f'{_uae_host}/idshub/token', 'userinfo': f'{_uae_host}/idshub/userinfo',
                'client_id': os.environ.get('UAEPASS_CLIENT_ID', 'sandbox_stage' if ENV_UAE == 'staging' else ''),
                'client_secret': os.environ.get('UAEPASS_CLIENT_SECRET', 'sandbox_stage' if ENV_UAE == 'staging' else ''),
                'scope': 'urn:uae:digitalid:profile:general', 'extra': {'acr_values': 'urn:safelayer:tws:policies:authentication:level:low'},
                'level_claim': 'userType', 'accepted': ('SOP2', 'SOP3'), 'id_claims': ('uuid', 'sub'),
                'name_claims': ('fullnameEN', 'name'), 'email_claim': 'email',
                'levels': {'SOP1': 'basic (Emirates ID not verified)', 'SOP2': 'Emirates ID verified', 'SOP3': 'verified in person by biometrics'}},
    'ekey': {'name': 'eKey', 'country': 'Bahrain', 'kind': 'oidc'},
    'nafath': {'name': 'Nafath', 'country': 'Saudi Arabia', 'kind': 'oidc'},
    'theqa': {'name': 'THEQA', 'country': 'Oman', 'kind': 'oidc'},
    'tawtheeq': {'name': 'Tawtheeq', 'country': 'Qatar', 'kind': 'oidc'},
    'kmid': {'name': 'Kuwait Mobile ID', 'country': 'Kuwait', 'kind': 'paci-sdk'},
}


def _env_config(key: str, p: dict) -> dict:
    """A country switched on by its environment variables (see the module note)."""
    e = lambda s: os.environ.get(f'NATIONALID_{key.upper()}_{s}', '')  # noqa: E731
    c = {**p, 'client_id': e('CLIENT_ID'), 'client_secret': e('CLIENT_SECRET'), 'scope': e('SCOPE') or 'openid profile email',
         'env': 'production', 'extra': {}, 'level_claim': e('LEVEL_CLAIM') or None,
         'accepted': tuple(x.strip() for x in e('ACCEPTED').split(',') if x.strip()) or None,
         'id_claims': ('sub',), 'name_claims': ('name',), 'email_claim': 'email', 'levels': {}}
    if e('DISCOVERY'):
        c['discovery'] = e('DISCOVERY')
    for k in ('authorize', 'token', 'userinfo'):
        if e(k.upper()):
            c[k] = e(k.upper())
    return c


def provider(key: str) -> dict | None:
    p = PROVIDERS.get(key)
    if p is None:
        return None
    return p if key == 'uaepass' else _env_config(key, p)


def available(key: str) -> bool:
    p = provider(key)
    return bool(p and p['kind'] == 'oidc' and p.get('client_id') and p.get('client_secret')
                and (p.get('discovery') or all(p.get(k) for k in ('authorize', 'token', 'userinfo'))))


def listing() -> list[dict]:
    """Every country, whether its button is on, and what switching it on needs (shown to medical staff)."""
    return [{'key': k, 'name': v['name'], 'country': v['country'], 'available': available(k),
             'env': provider(k).get('env') if available(k) else None, 'kind': v['kind']} for k, v in PROVIDERS.items()]


def _endpoints(p: dict) -> dict:
    if p.get('discovery') and not all(p.get(k) for k in ('authorize', 'token', 'userinfo')):
        d = httpx.get(p['discovery'], timeout=15).json()
        p = {**p, 'authorize': d['authorization_endpoint'], 'token': d['token_endpoint'], 'userinfo': d['userinfo_endpoint']}
    return p


_states: dict[str, tuple[str, str, float]] = {}       # state -> (provider, intent, created)
_identities: dict[str, tuple[dict, float]] = {}       # one-time token -> (verified identity for the request form, created)


def redirect_uri(key: str) -> str:
    return f'{REDIRECT_BASE}/{key}/callback'


def authorize_url(key: str, intent: str) -> str:
    p = _endpoints(provider(key))
    now = time.time()
    for k in [k for k, (_, _, t) in _states.items() if now - t > STATE_S]:
        _states.pop(k, None)
    state = secrets.token_urlsafe(24)
    _states[state] = (key, intent, now)
    return p['authorize'] + '?' + urlencode({'response_type': 'code', 'client_id': p['client_id'], 'scope': p['scope'],
                                             'state': state, 'redirect_uri': redirect_uri(key), **p['extra']})


def take_state(key: str, state: str) -> str | None:
    k, intent, t = _states.pop(state or '', (None, None, 0))
    return intent if k == key and time.time() - t <= STATE_S else None


def exchange_code(key: str, code: str) -> str:
    p = _endpoints(provider(key))
    r = httpx.post(p['token'], auth=(p['client_id'], p['client_secret']), timeout=20,
                   data={'grant_type': 'authorization_code', 'code': code, 'redirect_uri': redirect_uri(key)})
    r.raise_for_status()
    return r.json()['access_token']


def userinfo(key: str, token: str) -> dict:
    p = _endpoints(provider(key))
    r = httpx.get(p['userinfo'], headers={'Authorization': f'Bearer {token}'}, timeout=20)
    r.raise_for_status()
    return r.json()


def minimal(key: str, info: dict) -> dict:
    """The only identity facts SOLGUARD keeps (see the module note)."""
    p = provider(key)
    pick = lambda names: next((str(info[n]) for n in names if info.get(n)), '')  # noqa: E731
    name = pick(p['name_claims']) or ' '.join(x for x in (info.get('firstnameEN'), info.get('lastnameEN')) if x)
    return {'provider': key, 'id': pick(p['id_claims']), 'level': str(info.get(p['level_claim'])) if p.get('level_claim') else 'verified',
            'name': name.strip(), 'email': str(info.get(p['email_claim']) or '').strip().lower()}


def accepted(key: str, ident: dict) -> bool:
    """National identities are verified by the state; where a system also has weaker account types (UAE PASS basic),
    only the configured levels count for medical access."""
    acc = provider(key).get('accepted')
    return bool(ident['id']) and (not acc or ident['level'] in acc)


def level_text(key: str, level: str | None) -> str:
    p = provider(key) or {}
    return (p.get('levels') or {}).get(level or '', f"verified by {p.get('name', key)}")


def hold_identity(ident: dict) -> str:
    now = time.time()
    for k in [k for k, (_, t) in _identities.items() if now - t > IDENTITY_S]:
        _identities.pop(k, None)
    tok = secrets.token_urlsafe(24)
    _identities[tok] = (ident, now)
    return tok


def identity(tok: str | None, take: bool = False) -> dict | None:
    v = (_identities.pop if take else _identities.get)(tok or '', None)
    return v[0] if v and time.time() - v[1] <= IDENTITY_S else None
