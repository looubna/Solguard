"""Rules that must always hold, checked on thousands of random situations (fixed seed, so every run is the same).

  hotter            more heat where the worker is never gives a lower level
  heavier           harder work (more watts) never gives a lower level
  not_used_to_heat  a worker not used to the heat never gets a lower level than one used to it, all else equal
  input_lost        losing one input (all effort data, wristband signal, acclimatization) never lowers the level
  strain_floor      the level is never below the heat-strain model's level when its signal is good; one exception
                    (2.0.0): a stop from body signs alone without a second kind of sign is level 1, never lower, and
                    is marked unconfirmed (an emergency, level 3, is never held back); and (14 Nov 2026) the model's first
                    step (1) alone goes to the supervisor's list, level 0, marked supervisorOnly
  one_instruction   the instruction agent always gives exactly one instruction; "stop and rest" names minutes
  instruction_matches_level  at level 2 or more the instruction is never a soft one (slow down, normal, back to work)
  rest_hotter       hotter work never allows more work minutes per hour (rest place not hotter than work place)
  rest_heavier      harder work never allows more work minutes per hour
Each property: situations tried, how many broke it, the first examples. Writes docs/bench/<version>/properties.json.
"""
import json

import numpy as np

N = 2000
SOFT = {'normal', 'slow_down', 'back_to_work', 'hot_work_left', 'move_cool'}  # never the instruction at level 2 or more
SEED = 20261112


def _situation(rng) -> dict:
    acc = bool(rng.random() < 0.5)
    state = str(rng.choice(['work', 'work', 'work', 'recovery', 'hot_rest']))
    need = int(rng.choice([0, 0, 15, 30, 45]))
    done = int(rng.integers(0, need + 1)) if need else 0
    rec = 'not_required' if need == 0 else ('ok' if done >= 0.9 * need else 'short' if done >= 0.5 * need else 'insufficient')
    w = float(np.round(rng.uniform(20, 36), 1))
    return {
        # effort up to ACGIH's highest typical rate (very heavy, 520 W), the value assumed when effort is unknown
        'workload': {'class': str(rng.choice(['light', 'moderate', 'heavy', 'very_heavy'])), 'metabolicW': int(rng.integers(150, 521)),
                     'sdW': 30, 'mMethod': 'pandolf', 'source': 'camera'},
        'exposure': {'wbgt': w, 'wbgt60': float(np.round(w - rng.uniform(0, 2), 1)), 'state': state, 'recovery': rec,
                     'restRequired': need, 'restDone': done, 'minutesSinceRecovery': int(rng.integers(0, 200))},
        'acclim': {'status': 'acclimatized' if acc else 'acclimatizing', 'acclimatized': acc, 'confidence': 0.8,
                   'plan': None if acc else {'day': 2, 'of': 5, 'allowed_min': 192, 'used_min': int(rng.integers(0, 300)), 'over': False}},
        'strain': {'level': int(rng.choice([0, 0, 0, 1, 2, 3])), 'signal': 'ok', 'reasonKeys': []},
        'clothing': str(rng.choice(['work_clothes', 'double_layer_cloth', 'sms_coveralls'])),
        'site': {'banActive': bool(rng.random() < 0.1), 'wbgtStop': 32.1 if rng.random() < 0.3 else None, 'country': 'qatar'},
    }


def _level(s: dict) -> int:
    from central import engine as CE
    return CE.assess('W', **s)['level']


def _copy(s: dict) -> dict:
    return json.loads(json.dumps(s))


def run(n: int = N, seed: int = SEED, lost_inputs: tuple = ('workload', 'acclim', 'strain_signal')) -> dict:
    from central import engine as CE
    from heatsim import workrest
    from intervention import agent as A6
    rng = np.random.default_rng(seed)
    res = {}

    def record(name, tried, bad):
        res[name] = {'tried': tried, 'broken': len(bad), 'examples': bad[:5]}

    sits = [_situation(rng) for _ in range(n)]
    # hotter / heavier / not used to heat
    for name, change in (
            ('hotter', lambda s: (s['exposure'].__setitem__('wbgt', s['exposure']['wbgt'] + 1.5),
                                  s['exposure'].__setitem__('wbgt60', s['exposure']['wbgt60'] + 1.5))),
            ('heavier', lambda s: s['workload'].__setitem__('metabolicW', s['workload']['metabolicW'] + 100)),
            ('not_used_to_heat', lambda s: s['acclim'].update({'status': 'acclimatizing', 'acclimatized': False}))):
        bad = []
        for s in sits:
            if name == 'not_used_to_heat' and not s['acclim']['acclimatized']:
                continue
            b = _copy(s)
            change(b)
            la, lb = _level(s), _level(b)
            if lb < la:
                bad.append({'situation': s, 'before': la, 'after': lb})
        record(name, n if name != 'not_used_to_heat' else sum(s['acclim']['acclimatized'] for s in sits), bad)
    # one input lost
    bad, tried = [], 0
    for s in sits:
        la = _level(s)
        for lost in lost_inputs:
            tried += 1
            b = _copy(s)
            if lost == 'strain_signal':  # as worker/monitor.py: the last level is kept, at least 1 ("no signal")
                b['strain'] = {'level': max(s['strain']['level'], 1), 'signal': 'lost', 'reasonKeys': ['nosignal']}
            else:
                b[lost] = None
            lb = _level(b)
            if lb < la:
                bad.append({'lost': lost, 'before': la, 'after': lb, 'situation': s})
    record('input_lost', tried, bad)
    # strain floor and one instruction
    bad_f, bad_i, bad_s = [], [], []
    for s in sits:
        a = CE.assess('W', **s)
        cs = {f['code'] for f in a['factors'] if f['severity'] >= 1}
        held = (a['level'] == 1 and s['strain']['level'] == 2 and not (cs - CE.BODY_HR - CE.BODY_CORE - CE.BODY_MINOR)
                and not (cs & CE.BODY_HR and cs & CE.BODY_CORE))
        quiet = (a['level'] == 0 and s['strain']['level'] == 1 and s['strain'].get('signal') == 'ok'
                 and any(f['code'] == 'heat_strain' and f['params'].get('supervisorOnly') for f in a['factors']))
        if a['level'] < s['strain']['level'] and not held and not quiet:
            bad_f.append({'level': a['level'], 'strain': s['strain']['level'], 'situation': s})
        p = A6.plan(a, s['exposure'], s['acclim'])
        ins = p.get('instruction') or {}
        if not ins.get('what') or not ins.get('worker_key') or (ins['what'] == 'stop_rest' and not ins['params'].get('m')):
            bad_i.append({'instruction': ins, 'situation': s})
        if a['level'] >= 2 and ins.get('what') in SOFT:
            bad_s.append({'level': a['level'], 'instruction': ins.get('what'), 'situation': s})
    record('strain_floor', n, bad_f)
    record('one_instruction', n, bad_i)
    record('instruction_matches_level', n, bad_s)
    # work / rest per hour
    bad_h, bad_m, tried = [], [], 0
    for _ in range(n):
        mw, mr = int(rng.integers(150, 600)), int(rng.integers(100, 200))
        ww = float(np.round(rng.uniform(20, 36), 1))
        wr = float(np.round(ww - rng.uniform(0, 6), 1))
        kind, cav = str(rng.choice(['RAL', 'REL'])), float(rng.choice([0.0, 0.5, 3.0]))
        tried += 1
        a = workrest.allowed_work(mw, mr, ww, wr, kind, cav)['workMin']
        h = workrest.allowed_work(mw, mr, ww + 1.0, wr, kind, cav)['workMin']
        m = workrest.allowed_work(mw + 80, mr, ww, wr, kind, cav)['workMin']
        if h > a:
            bad_h.append({'m_work': mw, 'm_rest': mr, 'wbgt_work': ww, 'wbgt_rest': wr, 'kind': kind, 'cav': cav, 'before': a, 'hotter': h})
        if m > a:
            bad_m.append({'m_work': mw, 'm_rest': mr, 'wbgt_work': ww, 'wbgt_rest': wr, 'kind': kind, 'cav': cav, 'before': a, 'heavier': m})
    record('rest_hotter', tried, bad_h)
    record('rest_heavier', tried, bad_m)
    return {'seed': seed, 'situations': n, 'properties': res}


def main(out=None) -> dict:
    from bench.card import OUT
    r = run()
    p = out or OUT / 'properties.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=1, default=str))
    for k, v in r['properties'].items():
        print(f"{k:18s} tried {v['tried']:6d}  broken {v['broken']}")
    return r


if __name__ == '__main__':
    main()
