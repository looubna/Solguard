"""Agent 5 (engine/simsettings): rules, guard rails, the black-globe formula and the reasoning loop (scripted model)."""
import json
from types import SimpleNamespace as NS

import pytest

from simsettings import agent, llm_agent, rules

BASE = {'lat': 46.5, 'lon': 6.6, 'doy': 215, 'areaM2': 9500, 'pixelM': 0.05, 'tallestOutsideM': 20.0, 'surveyBeyondM': 100.0,
        'treeCells': 10, 'treeHeightM': 6.0, 'utcOffset': 1.0, 'measuredSplit': False, 'station': True, 'pois': []}


def vals(f, fitted=None):
    return {c['key']: c['value'] for c in rules.choose(f, fitted)}


def test_margin_covers_the_shadow_of_the_tallest_neighbour():
    assert vals(BASE)['MARGIN'] == 75                  # 20 m / tan(15°) = 74.6 m
    assert vals({**BASE, 'tallestOutsideM': 2})['MARGIN'] == 20     # never below 20 m
    assert vals({**BASE, 'tallestOutsideM': 90})['MARGIN'] == 150   # capped


def test_trees_follow_climate_and_hemisphere():
    hot = vals({**BASE, 'lat': 25.2})
    assert hot['CONIFER_TREES'] is True                # Gulf: evergreen
    south = vals({**BASE, 'lat': -33.9})
    assert (south['LEAF_START'], south['LEAF_END']) == (280, 120)
    assert vals(BASE)['CONIFER_TREES'] is False and vals(BASE)['LEAF_START'] == 97


def test_measured_direct_and_diffuse_switch_off_the_estimate():
    assert vals(BASE)['ONLYGLOBAL'] is True
    assert vals({**BASE, 'measuredSplit': True})['ONLYGLOBAL'] is False


def test_fitted_value_replaces_default_only_when_present():
    fit = {'values': {'ALBEDO_WALLS': {'value': 0.3, 'why': 'won on held-out data'}}}
    assert vals(BASE)['ALBEDO_WALLS'] == 0.2
    assert vals(BASE, fit)['ALBEDO_WALLS'] == 0.3


def test_person_and_sky_are_standard_values():
    v = vals(BASE)
    assert (v['ABS_S'], v['ABS_L'], v['POSTURE'], v['CYL'], v['ANISO']) == (0.70, 0.97, 0, True, True)


def test_guard_rails_refuse_fixed_out_of_range_and_untrialable():
    ok, bad = llm_agent.check_changes([{'key': 'ABS_S', 'value': 0.5}, {'key': 'ALBEDO_WALLS', 'value': 2.0},
                                       {'key': 'emis_walls', 'value': 0.95}, {'key': 'NOPE', 'value': 1}])
    assert ok == {'EMIS_WALLS': 0.95} and len(bad) == 3
    ok, bad = llm_agent.check_changes([{'key': 'CELL', 'value': 0.5}], trial=True)
    assert not ok and 'cannot be trialled' in bad[0]
    ok, _ = llm_agent.check_changes([{'key': 'LANDCOVER', 'value': 0}])
    assert ok == {'LANDCOVER': False}


def test_globe_formula():
    assert agent.tmrt_from_globe(30, 30, 1) == pytest.approx(30, abs=1e-6)      # no difference: Tmrt = globe
    assert agent.tmrt_from_globe(45, 30, 1) > 45                                # a hot globe in wind: Tmrt above it


def call(i, name, args):
    return {'id': i, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}


def test_reasoning_loop_with_a_scripted_model(tmp_path, monkeypatch):
    sug = {'facts': {}, 'checks': [], 'expected': {}, 'pois': [], 'settings': [
        {'key': 'ALBEDO_WALLS', 'name': 'Wall reflection', 'unit': '', 'value': 0.2, 'how': 'fit', 'why': 'default'}]}
    monkeypatch.setattr(agent, 'suggest', lambda f: sug)
    monkeypatch.setattr(agent, 'fitted', lambda: None)
    monkeypatch.setattr(llm_agent, 'USAGE_LOG', tmp_path / 'usage.jsonl')
    script = [
        {'finish_reason': 'tool_calls', 'message': {'content': '', 'tool_calls': [
            call('t1', 'get_site', {}), call('t2', 'web_search', {'query': 'concrete wall albedo'})]}},
        {'finish_reason': 'stop', 'message': {'content': 'Walls look like concrete.'}},   # words, no tool: asked again
        {'finish_reason': 'tool_calls', 'message': {'content': '', 'tool_calls': [call('t3', 'propose_settings', {
            'summary': 'Concrete walls reflect more.', 'changes': [
                {'key': 'ALBEDO_WALLS', 'value': 0.35, 'why': 'Site walls are bare concrete.', 'sources': ['https://example.org/a']},
                {'key': 'ABS_S', 'value': 0.5, 'why': 'no', 'sources': []}]})]}},
    ]
    seen = []

    def chat(messages, tools=None):
        seen.append([dict(m) for m in messages])
        return script[len(seen) - 1]

    class Http:
        def get(self, url, params=None):
            assert url.endswith('/search') and params['format'] == 'json'
            return NS(raise_for_status=lambda: None, json=lambda: {'results': [{'title': 'A', 'url': 'https://example.org/a', 'content': 'albedo 0.35'}]})
    res = llm_agent.Session(tmp_path, chat=chat, http=Http()).run()
    assert res['proposal']['changes'] == [{'key': 'ALBEDO_WALLS', 'value': 0.35, 'why': 'Site walls are bare concrete.',
                                           'sources': ['https://example.org/a']}]
    assert res['proposal']['refused'] and res['searches'] == ['concrete wall albedo']
    assert res['sources'][0]['url'] == 'https://example.org/a'
    tool_msgs = [m for m in seen[1] if m['role'] == 'tool']
    assert [m['tool_call_id'] for m in tool_msgs] == ['t1', 't2'] and 'settings' in json.loads(tool_msgs[0]['content'])
    assert seen[2][-1] == {'role': 'user', 'content': 'Please give your final answer with the propose_settings tool.'}
    assert json.loads((tmp_path / 'simsettings_agent.json').read_text())['proposal']['summary'] == 'Concrete walls reflect more.'


def test_web_fetch_refuses_local_addresses():
    assert not llm_agent.public_url('http://127.0.0.1:8000/auth/users')
    assert not llm_agent.public_url('http://192.168.1.10/')
    assert not llm_agent.public_url('file:///etc/passwd')
    assert llm_agent.page_text('<p>a<script>x</script> &amp; b</p>') == 'a & b'


def test_token_caps_stop_a_run_and_are_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, 'suggest', lambda f: {'facts': {}, 'checks': [], 'expected': {}, 'pois': [], 'settings': []})
    monkeypatch.setattr(agent, 'fitted', lambda: None)
    log = tmp_path / 'usage.jsonl'
    monkeypatch.setattr(llm_agent, 'USAGE_LOG', log)
    monkeypatch.setattr(llm_agent, 'config', lambda: {'AGENT5_MODEL': 'm', 'SEARXNG_URL': '', 'AGENT5_BASE_URL': 'x', 'AGENT5_API_KEY': 'y',
                                                       'AGENT5_RUN_TOKENS': 100_000, 'AGENT5_MONTH_TOKENS': 1_000_000})
    calls = []

    def chat(messages, tools=None):  # a model that keeps calling tools and never answers
        calls.append(messages[-1])
        return {'finish_reason': 'tool_calls', '_tokens': 40_000, 'message': {'content': '', 'tool_calls': [call(f't{len(calls)}', 'get_site', {})]}}
    res = llm_agent.Session(tmp_path, chat=chat).run()
    assert res['stop'] == 'token budget reached' and res['tokens'] == 120_000 and len(calls) == 3
    assert any('final answer now' in str(m.get('content')) for m in calls)       # warned before the cap
    assert json.loads(log.read_text())['tokens'] == 120_000
    assert llm_agent.month_usage() == 120_000


def test_uniform_ground_rule():
    from simsettings import rules
    flat = {'lat': 32.0, 'groundMaterials': 2, 'tallestInsideM': 0.0, 'treePct': 0.0}
    v = lambda f: {c['key']: c['value'] for c in rules.choose(f)}['LANDCOVER']
    assert v(flat) is False
    assert v({**flat, 'groundMaterials': 4}) is True       # mixed ground keeps the material map
    assert v({**flat, 'tallestInsideM': 20.0}) is True     # buildings: walls and shade make the map matter
    assert v({**flat, 'treePct': 5.0}) is True


def test_library_blind_blocks_solweig_sources():
    from simsettings import llm_agent as L
    assert L.library_source('https://umep-docs.readthedocs.io/en/latest/OtherManuals/SOLWEIG.html')
    assert L.library_source('https://umep-dev.github.io/solweig/PARAMS_SIMPLE/')
    assert L.library_source('', 'SOLWEIG 1.0 - modelling spatial variations of 3D radiant fluxes')
    assert L.library_source('https://x.org/a', '', 'albedo values used in UMEP land cover')
    assert not L.library_source('https://www.engineeringtoolbox.com/emissivity-coefficients-d_447.html', 'Emissivity coefficients')


def test_library_blind_session_hides_and_refuses_solweig_pages(tmp_path, monkeypatch):
    sug = {'facts': {}, 'checks': [], 'expected': {}, 'pois': [], 'settings': [
        {'key': 'ALBEDO_WALLS', 'name': 'Wall reflection', 'unit': '', 'value': 0.2, 'how': 'rule', 'why': 'UMEP default (not fitted yet).'}]}
    monkeypatch.setattr(agent, 'suggest', lambda f: sug)
    monkeypatch.setattr(agent, 'fitted', lambda: None)
    monkeypatch.setattr(llm_agent, 'USAGE_LOG', tmp_path / 'usage.jsonl')
    monkeypatch.setattr(llm_agent, 'public_url', lambda u: True)
    script = [
        {'finish_reason': 'tool_calls', 'message': {'content': '', 'tool_calls': [
            call('t1', 'get_site', {}), call('t2', 'web_search', {'query': 'SOLWEIG wall albedo'}),
            call('t3', 'web_fetch', {'url': 'https://umep-docs.readthedocs.io/en/latest/OtherManuals/SOLWEIG.html'}),
            call('t4', 'web_fetch', {'url': 'https://example.org/walls'})]}},
        {'finish_reason': 'tool_calls', 'message': {'content': '', 'tool_calls': [call('t5', 'propose_settings', {'summary': 'none', 'changes': []})]}},
    ]
    seen = []

    def chat(messages, tools=None):
        seen.append([dict(m) for m in messages])
        return script[len(seen) - 1]

    class Http:
        def get(self, url, params=None):
            if url.endswith('/search'):
                return NS(raise_for_status=lambda: None, json=lambda: {'results': [
                    {'title': 'SOLWEIG manual', 'url': 'https://umep-docs.readthedocs.io/x', 'content': 'albedo 0.2'},
                    {'title': 'Brick albedo', 'url': 'https://example.org/brick', 'content': 'brick 0.3'}]})
            return NS(url=url, headers={'content-type': 'text/html'}, text='<p>The UMEP default wall albedo is 0.2</p>')
    res = llm_agent.Session(tmp_path, chat=chat, http=Http(), library_blind=True).run()
    tool = {m['tool_call_id']: json.loads(m['content']) for m in seen[1] if m['role'] == 'tool'}
    assert 'blocked' in seen[0][0]['content']                                      # told in the system prompt
    assert tool['t1']['settings'][0]['why'] == 'Starting value from the rules.'     # no "UMEP default" hint
    assert [x['url'] for x in tool['t2']['results']] == ['https://example.org/brick']
    assert 'blocked' in tool['t3']['error'] and 'blocked' in tool['t4']['error']    # by URL, and by page text
    assert res['libraryBlind'] and len(res['blocked']) == 3


def test_mission_index_errors_and_paired():
    from simsettings import mission
    rows = [{'sim': 50.0, 'obs': 50.0, 'ta': 32.0, 'rh': 40.0, 'ws': 1.5}, {'sim': 40.0, 'obs': 40.0, 'ta': 28.0, 'rh': 60.0, 'ws': 2.0}]
    e = mission.errors([dict(r) for r in rows])
    assert e['tmrt']['rmse'] == 0 and all(e[k]['rmse'] == 0 and e[k]['wrongLevelPct'] == 0 for k in ('utci', 'pet', 'wbgt'))
    hot = [{**r, 'sim': r['obs'] + 10} for r in rows]
    e = mission.errors(hot)
    assert e['utci']['bias'] > 0 and e['pet']['bias'] > 0 and e['wbgt']['bias'] > 0   # warmer Tmrt -> warmer indices
    a = [{'sim': o + 5, 'obs': o} for o in range(40)]
    b = [{'sim': o + 1, 'obs': o} for o in range(40)]
    p = mission.paired(a, b)
    assert p['diff'] == -4.0 and p['verdict'] == 'better' and p['closerHoursPct'] == 100
    assert mission.paired(a, a)['verdict'] == 'same'


def test_live_black_globe_readings_count(tmp_path):
    """A connected station that sends tg (black-globe temperature) makes the radiant-heat check possible."""
    import json
    from simsettings import facts, rules
    f = tmp_path / 'site'
    f.mkdir()
    (f / 'analysis.json').write_text(json.dumps({'id': 'site', 'date': '2026-07-01'}))
    (f / 'boundary.geojson').write_text(json.dumps({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[[6.57, 46.55], [6.58, 46.55], [6.58, 46.56], [6.57, 46.55]]]}}))
    (f / 'station_live.csv').write_text('station,time,ta,rh,ghi,ws,tg\ns1,2026-07-01T10:05:00,30,40,800,2,45.1\ns1,2026-07-01T10:35:00,31,40,820,2,46.0\n'
                                        's1,2026-07-01T11:05:00,32,38,850,2,\ns1,2026-06-30T10:05:00,30,40,800,2,44\n')
    fa = facts.site_facts(f)
    assert fa['globeHours'] == 1                                     # one hour of the analysis day has globe readings
    (f / 'station_live.csv').write_text('station,time,ta,rh,ghi,ws\ns1,2026-07-01T10:05:00,30,40,800,2\n')
    import os
    os.utime(f / 'station_live.csv', (1e9, 1e9))                    # a later upload (the facts cache follows file times)
    fb = facts.site_facts(f)
    assert not fb.get('globeHours')
    c = [x for x in rules.checks(fb, [{'key': 'MARGIN', 'value': 50}]) if 'black-globe' in x['text']][0]
    assert not c['ok'] and c['action'] == {'kind': 'add_globe'}
