"""Agent 1 (workload & activity): rules, geometry, features, bouts, message contract, fusion, matching."""
import datetime as dt

import numpy as np
import pytest

from workload import ACTIVITIES, contract, features as F, imu, workload
from workload.activity import bouts, to_canonical, viterbi
from workload.geometry import Ground, ground_speed


def test_rules_cover_every_activity_with_sources():
    r = workload.rules()
    assert set(r['activities']) == set(ACTIVITIES)
    for a, v in r['activities'].items():
        lo, hi = v['met']
        assert 1.0 <= lo < hi <= 12, a
        assert v['sources'], a


def test_acsm_walking():
    assert workload.acsm_walking_met(0) == pytest.approx(1.0)
    assert workload.acsm_walking_met(1.34) == pytest.approx((3.5 + 0.1 * 80.4) / 3.5, rel=1e-3)  # 4.8 km/h ~ 3.3 MET


def test_workload_classes_follow_activity():
    idle = workload.estimate({'idle': 1.0}, {})
    dig = workload.estimate({'dig_shovel': 1.0}, {'motion_energy': 0.5, 'repetition_per_min': 30})
    assert idle['class'] in ('rest', 'light') and dig['class'] in ('heavy', 'very_heavy')
    assert sum(dig['class_probs'].values()) == pytest.approx(1, abs=0.01)
    assert dig['kind'] == 'heuristic' and dig['metabolic_w'][0] < dig['metabolic_w'][1]


def test_low_confidence_widens_the_estimate():
    hi = workload.estimate({'carry': 1.0}, {}, confidence=1.0)
    lo = workload.estimate({'carry': 1.0}, {}, confidence=0.1)
    assert (lo['metabolic_w'][1] - lo['metabolic_w'][0]) > (hi['metabolic_w'][1] - hi['metabolic_w'][0])
    assert max(lo['class_probs'].values()) < max(hi['class_probs'].values())


def test_walking_speed_sets_walk_met():
    slow = workload.estimate({'walk': 1.0}, {'speed_mps': 0.6})
    fast = workload.estimate({'walk': 1.0}, {'speed_mps': 1.6})
    assert fast['met'] > slow['met']


def test_homography_and_speed():
    g = Ground([[0, 0], [100, 0], [100, 100], [0, 100]], [[0, 0], [10, 0], [10, 10], [0, 10]])
    assert g.reprojection_error_m() < 1e-6
    assert g.to_ground([50, 50])[0] == pytest.approx([5, 5])
    t = np.arange(50) / 10
    xy = np.c_[1.2 * t, np.zeros_like(t)]
    assert np.median(ground_speed(xy, t)) == pytest.approx(1.2, abs=0.05)


def _skeleton(T=30, trunk_deg=0.0, wrist_osc=0.0, fps=10):
    """Synthetic COCO-17 person, 300 px tall, optional trunk lean and wrist oscillation."""
    kp = np.zeros((T, 17, 3))
    kp[..., 2] = 0.9
    hip = np.array([200.0, 300.0])
    th = np.radians(trunk_deg)
    sho = hip + 100 * np.array([np.sin(th), -np.cos(th)])
    pts = {'nose': sho + [0, -30], 'l_eye': sho + [-5, -35], 'r_eye': sho + [5, -35], 'l_ear': sho + [-10, -32],
           'r_ear': sho + [10, -32], 'l_sho': sho + [-20, 0], 'r_sho': sho + [20, 0], 'l_elb': sho + [-25, 45],
           'r_elb': sho + [25, 45], 'l_wri': sho + [-25, 90], 'r_wri': sho + [25, 90], 'l_hip': hip + [-15, 0],
           'r_hip': hip + [15, 0], 'l_knee': hip + [-15, 50], 'r_knee': hip + [15, 50], 'l_ank': hip + [-15, 100],
           'r_ank': hip + [15, 100]}
    for n, p in pts.items():
        kp[:, F.J[n], :2] = p
    if wrist_osc:
        osc = 20 * np.sin(2 * np.pi * wrist_osc / 60 * np.arange(T) / fps)
        kp[:, F.J['l_wri'], 1] += osc
        kp[:, F.J['r_wri'], 1] += osc
    return kp


def test_features_trunk_and_repetition():
    f = F.frame_features(F.clean(_skeleton(trunk_deg=45)))
    assert np.nanmedian(f['trunk']) == pytest.approx(45, abs=1)
    kp = _skeleton(T=60, wrist_osc=30)
    f = F.frame_features(F.clean(kp))
    x, extra = F.window_features(f, slice(0, 60), 10.0)
    assert len(x) == len(F.feature_names())
    assert extra['intensity']['repetition_per_min'] == pytest.approx(30, rel=0.15)


def test_clean_fills_short_gaps_only():
    kp = _skeleton(T=30)
    kp[10:13, F.J['l_wri'], 2] = 0.0   # 3-frame gap -> filled
    kp[15:27, F.J['r_wri'], 2] = 0.0   # 12-frame gap -> left missing
    c = F.clean(kp, max_gap=5)
    assert np.isfinite(c[10:13, F.J['l_wri'], 0]).all()
    assert np.isnan(c[15:27, F.J['r_wri'], 0]).all()


def test_viterbi_removes_flicker_and_bouts():
    P = np.array([[0.9, 0.1]] * 5 + [[0.4, 0.6]] + [[0.9, 0.1]] * 5 + [[0.1, 0.9]] * 8)
    path = viterbi(P, stay=0.9)
    assert path[5] == 0 and path[-1] == 1
    b = bouts(P, ['walk', 'carry'], 0.0, 1.0)
    assert [x['label'] for x in b] == ['walk', 'carry'] and b[1]['start_s'] == pytest.approx(11)


def test_to_canonical():
    assert to_canonical({'walk_straight': 0.5, 'walk_winding': 0.3, 'pushing_cart': 0.2},
                        {'walk_straight': 'walk', 'walk_winding': 'walk', 'pushing_cart': 'push_pull'}) == {'walk': 0.8, 'push_pull': 0.2}


def test_contract_message_validates():
    wl = workload.estimate({'carry': 0.7, 'walk': 0.3}, {'speed_mps': 1.0})
    m = contract.message(ts=dt.datetime(2026, 11, 2, 14, 5, tzinfo=dt.timezone.utc), window_s=60, track_id='cam1-3', camera='cam1',
                         activity={'current': 'carry', 'probs': {'carry': 0.7, 'walk': 0.3}, 'bouts': []},
                         intensity={'speed_mps': 1.0}, workload=wl,
                         quality={'confidence': 0.8})
    assert contract.validate(m) == []
    bad = {**m, 'activity': {**m['activity'], 'current': 'dancing'}}
    assert any('unknown activity' in e for e in contract.validate(bad))


def test_fusion_weights_by_confidence():
    p, src = imu.fuse({'walk': 0.9, 'carry': 0.1}, 0.2, {'walk': 0.2, 'carry': 0.8}, 0.8)
    assert src == 'fused' and p['carry'] > p['walk']
    assert imu.fuse(None, 0, {'walk': 1.0}, 0.5) == ({'walk': 1.0}, 'imu')
    assert imu.fuse({'walk': 1.0}, 0.5, None, 0)[1] == 'cctv'


def test_motion_matching_finds_the_right_track():
    rng = np.random.default_rng(1)
    fps, hz, T = 10, 100, 40
    def wrist_track(seed):
        r = np.random.default_rng(seed)
        y = np.cumsum(r.normal(0, 3, T * fps))
        return np.c_[np.full(T * fps, 100.0), 200 + y]
    tracks = {k: wrist_track(k) for k in range(5)}
    # device of worker 2: acceleration magnitude follows that wrist's image acceleration (+ noise), at 100 Hz
    v = np.gradient(tracks[2][:, 1]) * fps
    a = np.abs(np.gradient(v) * fps)
    acc = 1 + np.interp(np.arange(T * hz) / hz, np.arange(T * fps) / fps, a) / 500 + rng.normal(0, 0.01, T * hz)
    scores = {k: imu.match_score(acc, hz, tr, fps)[0] for k, tr in tracks.items()}
    assert max(scores, key=scores.get) == 2


def test_gps_identity_links_tracks_to_the_right_worker():
    from workload import identity as I
    rng = np.random.default_rng(4)
    tracks, gps, owner = I._simulate(rng, sigma=5.0, gps_every=5.0)
    links = I.link(tracks, gps, sigma=5.0)
    assert len(links) > 0.6 * len(tracks)
    right = sum(links[t]['worker'] == owner[t] for t in links)
    assert right / len(links) > 0.95


def test_gps_identity_never_extrapolates_and_needs_overlap():
    import pandas as pd
    from workload import identity as I
    tr = pd.DataFrame({'t': np.arange(0, 10), 'x': 0.0, 'y': 0.0})
    later = pd.DataFrame({'t': np.arange(30, 60, 2), 'x': 0.0, 'y': 0.0})
    assert I.score(tr, later) is None                      # GPS only after the track: no evidence
    assert I.link({'a': tr}, {'W1': later}) == {}


def test_stitching_never_merges_two_people():
    from workload import identity as I
    for seed in range(3):
        tracks, _, owner = I._simulate(np.random.default_rng(seed), sigma=5.0)
        for chain in I.stitch(tracks).values():
            assert len({owner[p] for p in chain}) == 1


def test_appearance_combination_keeps_zero_shot_mass_for_untrained_activities():
    from sklearn.linear_model import LogisticRegression
    from workload.appearance import PROMPTS, combine
    zs_classes = list(PROMPTS)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 512 + len(zs_classes)))
    y = np.array(['carry', 'climb'] * 20)
    probe = {'model': LogisticRegression(max_iter=500).fit(X, y), 'classes': ['carry', 'climb']}
    zs = np.zeros(len(zs_classes))
    zs[zs_classes.index('walk')] = 0.7       # zero-shot says mostly walking (not a trained class)
    zs[zs_classes.index('carry')] = 0.3
    p = combine(probe, rng.normal(size=512), zs, zs_classes)
    assert abs(sum(p.values()) - 1) < 1e-3
    assert p['walk'] == pytest.approx(0.7, abs=1e-3)
    assert p.get('carry', 0) + p.get('climb', 0) == pytest.approx(0.3, abs=1e-3)


def test_safe_pickle_refuses_code(tmp_path):
    import pickle
    from workload import safe_pickle

    class Evil:
        def __reduce__(self):
            return (print, ('this would run',))
    p = tmp_path / 'evil.pkl'
    p.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        safe_pickle.load(p)
    q = tmp_path / 'ok.pkl'
    q.write_bytes(pickle.dumps({'a': np.arange(3), 'b': [1, 2]}, protocol=2))
    assert list(safe_pickle.load(q)['a']) == [0, 1, 2]


def test_slow_path_blend_keeps_other_activities():
    from workload import vlm
    fast = {'walk': 0.2, 'idle': 0.1, 'hand_tool': 0.4, 'lift_lower': 0.3}   # lift_lower: unknown to the slow model
    slow = {'carry': 0.05, 'climb': 0.0, 'dig_shovel': 0.0, 'hand_tool': 0.05, 'overhead_work': 0.0, 'walk': 0.1, 'idle': 0.8}
    p = vlm.combine_slow(fast, slow)
    assert abs(sum(p.values()) - 1) < 0.01
    assert p['lift_lower'] == 0.3                       # the fast path's mass outside the slow classes is kept
    assert p['idle'] > p['hand_tool']                   # the slow check (resting) outweighs the fast path
    assert p['idle'] == round(0.7 * (0.7 * 0.8 + 0.3 * 0.1 / 0.7), 4)
