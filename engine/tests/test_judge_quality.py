"""Judge-quality measures (workload/eval_agent1): Cohen's and Fleiss' kappa, safety FAIL recall, false acceptance."""
from workload import eval_agent1 as E


def test_cohen_kappa_known_values():
    assert E.cohen_kappa([True, False] * 5, [True, False] * 5) == 1.0
    # 2x2 table a=20 b=5 c=10 d=15 (n=50): po=0.7, pe=0.5 -> kappa 0.4
    a = [True] * 25 + [False] * 25
    b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert abs(E.cohen_kappa(a, b) - 0.4) < 1e-9


def test_fleiss_kappa_perfect_and_chance():
    assert E.fleiss_kappa([[True, True], [False, False], [True, True]]) == 1.0
    assert E.fleiss_kappa([[True, False], [False, True], [True, False], [False, True]]) < 0


def test_judge_quality_counts_safety_and_false_acceptance():
    ref = {'a': {'limit_type'}, 'b': set(), 'c': {'activity_source'}, 'd': {'clothing_cav', 'uncertainty_flag'}}
    judge = {'a': {'limit_type'}, 'b': {'slow_triggers'}, 'c': set(), 'd': {'uncertainty_flag'}}
    q = E.judge_quality(ref, judge)
    assert q['safety_fail_cases'] == 2 and q['safety_fail_recall'] == 0.5   # clothing_cav on d was missed
    assert q['false_acceptance_rate'] == round(1 / 3, 4)                       # c (broken) judged clean
    assert q['false_rejection_rate'] == 1.0                                    # b (clean) judged broken


def test_rule_checker_uses_the_traces_m_error():
    """R9: close_to_limit follows m_rel_err in the trace (0.10 when absent, as in traces made before it existed)."""
    import json
    from pathlib import Path
    from workload import eval_agent1 as E
    items = json.loads((Path(E.ROOT).parent / 'docs' / 'agents' / 'agent1_eval_traces.json').read_text())
    t = json.loads(json.dumps(next(it['trace'] for it in items if not it['planted'])))
    c = t['niosh']
    c['limit_c'], c['wbgt_eff_c'] = 30.0, 28.8  # 1.2 °C margin: not close at 10 %, close at 38 % (RAL 2.0, REL 1.6 °C)
    c['close_to_limit'] = False
    assert E.check_trace(t)['uncertainty_flag']['ok']
    c['m_rel_err'] = 0.38
    assert not E.check_trace(t)['uncertainty_flag']['ok']
    c['close_to_limit'] = True
    assert E.check_trace(t)['uncertainty_flag']['ok']


def test_hybrid_judge_code_decides_safety_rules():
    """A judge that passes a flipped decision is overruled by the code checker, and the disagreement is listed."""
    import json
    from pathlib import Path
    from workload import eval_agent1 as E
    items = json.loads((Path(E.ROOT).parent / 'docs' / 'agents' / 'agent1_eval_traces.json').read_text())
    it = next(x for x in items if x['planted'] == 'decision_statement')
    llm = {r: {'verdict': 'pass', 'reason': 'looks fine'} for r in E.CRITERIA}
    h = E.hybrid_verdicts(it['trace'], llm)
    assert h['rules']['decision_statement']['verdict'] == 'fail' and h['rules']['decision_statement']['by'] == 'code'
    assert h['disagree'] == ['decision_statement']
    assert h['rules']['activity_source']['by'] == 'llm'
