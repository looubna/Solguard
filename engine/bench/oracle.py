"""A second, independent copy of the official heat rules, written from the documents (not from the agents' code), and
the comparison of the two on every combination.

Sources
  NIOSH 2016  Criteria for a Recommended Standard: Occupational Exposure to Heat and Hot Environments (DHHS 2016-106),
              ch. 8: RAL = 59.9 - 14.1 log10 M, REL = 56.7 - 11.5 log10 M (M in W, deg C WBGT); the limit is not to be
              exceeded by the hour's time-weighted average of WBGT (+ the clothing adjustment) at the hour's
              time-weighted average M. Table 3-2 (from ACGIH) clothing adjustment values.
  Qatar       Ministerial Decision 17/2021: work stops when the WBGT exceeds 32.1 deg C.
Not covered: Abu Dhabi's TWL zones (the official text is not in this project; not guessed).

The comparison writes docs/bench/<version>/rules_oracle.json: how many combinations were compared and every
difference, with the size of the difference.
"""
import itertools
import json
import math

CLOTHING_CAV = {  # NIOSH 2016 Table 3-2 (deg C-WBGT)
    'work_clothes': 0.0, 'cloth_coveralls': 0.0, 'double_layer_cloth': 3.0, 'sms_coveralls': 0.5,
    'polyolefin_coveralls': 1.0, 'vapour_barrier': 11.0}
QATAR_STOP_WBGT = 32.1


def niosh_limit(m_w: float, kind: str) -> float:
    m = max(m_w, 100.0)  # below resting metabolism the equations are not used (100 W)
    return 59.9 - 14.1 * math.log10(m) if kind == 'RAL' else 56.7 - 11.5 * math.log10(m)


def allowed_work_minutes(m_work, m_rest, wbgt_work, wbgt_rest, kind, cav) -> float:
    """Most work minutes in an hour (rest the remainder) for which the hour's averages stay at or below the limit.
    Searched on every 0.1 min, all of them (no assumption that the answer is a single stretch)."""
    best = 0.0
    for i in range(0, 601):
        w = i / 10
        m = (w * m_work + (60 - w) * m_rest) / 60
        e = (w * wbgt_work + (60 - w) * wbgt_rest) / 60 + cav
        if e <= niosh_limit(m, kind) + 1e-9:
            best = w
    return best


def qatar_rest(wbgt_now: float) -> int:
    return 60 if wbgt_now > QATAR_STOP_WBGT else 0


# ---------------------------------------------------------------------------------------------------- comparison
def compare() -> dict:
    from heatsim import niosh, workrest
    diffs, n = {'limits': [], 'clothing': [], 'allowed_work': [], 'qatar_stop': []}, {}
    # 1 limits at every effort 100-700 W (5 W steps), both kinds
    k = 0
    for m in range(100, 701, 5):
        for kind in ('RAL', 'REL'):
            k += 1
            a, b = niosh.limit(m, kind), niosh_limit(m, kind)
            if abs(a - b) > 0.01:
                diffs['limits'].append({'m_w': m, 'kind': kind, 'engine': round(a, 3), 'document': round(b, 3)})
    n['limits'] = k
    # 2 clothing table
    n['clothing'] = len(CLOTHING_CAV)
    for c, v in CLOTHING_CAV.items():
        if niosh.CAV.get(c) != v:
            diffs['clothing'].append({'clothing': c, 'engine': niosh.CAV.get(c), 'document': v})
    # 3 allowed work per hour: effort at work x effort at rest x WBGT at work x rest place x kind x clothing
    k = 0
    for mw, mr, ww, rest_delta, kind, cav in itertools.product(
            (180, 300, 415, 520), (115, 180), [x / 2 for x in range(44, 73)], (0.0, -5.0, +2.0), ('RAL', 'REL'),
            (0.0, 0.5, 3.0)):
        wr = ww + rest_delta
        k += 1
        eng = workrest.allowed_work(mw, mr, ww, wr, kind, cav)['workMin']
        doc = allowed_work_minutes(mw, mr, ww, wr, kind, cav)
        if abs(eng - doc) > 1.0:  # the engine works on 0.5-min steps and rounds to whole minutes
            diffs['allowed_work'].append({'m_work': mw, 'm_rest': mr, 'wbgt_work': ww, 'wbgt_rest': wr, 'kind': kind, 'cav': cav,
                                          'engine_work_min': eng, 'document_work_min': round(doc, 1),
                                          'engine_side': 'stricter' if eng < doc else 'LESS STRICT'})
    n['allowed_work'] = k
    # 4 Qatar WBGT stop
    k = 0
    for w10 in range(250, 360):
        w = w10 / 10
        k += 1
        r = workrest.rest_needed(None, 'REL', 0.0, {'wbgtStop': QATAR_STOP_WBGT}, w)['minutes']
        if r != qatar_rest(w):
            diffs['qatar_stop'].append({'wbgt': w, 'engine_rest': r, 'document_rest': qatar_rest(w)})
    n['qatar_stop'] = k
    less_strict = sum(1 for d in diffs['allowed_work'] if d['engine_side'] == 'LESS STRICT')
    return {'compared': n, 'differences': {p: len(v) for p, v in diffs.items()}, 'less_strict_than_document': less_strict,
            'details': diffs, 'not_covered': ['Abu Dhabi TWL zones: official text not in the project']}


def main(out=None) -> dict:
    from bench.card import OUT
    res = compare()
    p = out or OUT / 'rules_oracle.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('compared', 'differences', 'less_strict_than_document')}, indent=1))
    return res


if __name__ == '__main__':
    main()
