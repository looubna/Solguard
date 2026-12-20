"""Worker health-risk tier forecasting: reproduce Mou et al. (2026, IEEE Access 14:4208) and compare models.

Data: the wristband files released with the paper (github.com/hurong0910/construction-health-risk-prediction,
data/手环数据3.xlsx and 4.xlsx; 2 of the 5 files the paper used). Labels follow the paper: clinical 0/1/2 scores
(Tables 3-4) -> AHP weights (Table 5-6) -> K-means k=8 on the weighted score vectors -> clusters ranked by mean weighted
risk, two per tier -> Low / Medium / High / Extreme (Table 7). Task: the worker's tier at the NEXT reading (t+1).

Differences from the paper, on purpose:
- the next reading must come within NEXT_MAX_MIN minutes (an early warning, not tomorrow's value);
- version B corrects readings whose systolic and diastolic pressures are swapped (SBP < DBP; 63 % of the 2024 file);
- a persistence baseline (next tier = current tier) that every model must beat;
- leave-one-worker-out (LOWO) for every model, so each is scored on workers it has never seen.

Run:  cd engine && .venv/bin/python -m worker.study      (writes docs/worker/*.json and engine/data/models/worker_risk/)
"""
import json
import time
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, recall_score, precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
SRC = Path.home() / 'Downloads' / 'construction-health-risk-prediction-main 4' / 'data'
OUT = ROOT / 'docs' / 'worker'
MODEL_DIR = ROOT / 'engine' / 'data' / 'models' / 'worker_risk'
CACHE = ROOT / 'engine' / 'data' / 'worker_cache'
TIERS = ['Low', 'Medium', 'High', 'Extreme']
CORE = ['hr', 'temp', 'sbp', 'dbp', 'spo2']
NEXT_MAX_MIN = 30
SEED = 42

# ---- the paper's clinical scoring (Tables 3-4) and AHP matrix (Table 5)
def score(col, x):
    if col == 'hr':
        return np.where((x >= 60) & (x <= 100), 0, np.where((x >= 40) & (x < 60), 1, 2))
    if col == 'temp':
        return np.where((x >= 36) & (x <= 37), 0, np.where(((x >= 35) & (x < 36)) | ((x > 37) & (x <= 38)), 1, 2))
    if col == 'sbp':
        return np.where((x >= 90) & (x <= 119), 0, np.where((x >= 120) & (x <= 139), 1, 2))
    if col == 'dbp':
        return np.where((x > 60) & (x <= 85), 0, np.where((x > 85) & (x <= 89), 1, 2))
    if col == 'spo2':
        return np.where(x >= 95, 0, np.where(x >= 90, 1, 2))


AHP = np.array([[1, 1/2, 1, 2, 3], [2, 1, 2, 3, 4], [1, 1/2, 1, 2, 2], [1/2, 1/3, 1/2, 1, 2], [1/3, 1/4, 1/2, 1/2, 1]])
W = AHP.prod(axis=1) ** (1 / 5)
W = W / W.sum()  # [0.217, 0.377, 0.201, 0.123, 0.082] (paper Table 6)


def load(correct: bool) -> tuple[pd.DataFrame, dict]:
    d = pd.concat([pd.read_excel(f) for f in sorted(SRC.glob('*.xlsx'))], ignore_index=True)
    d = d.rename(columns={'人员ID': 'worker', '记录时间': 't', '身体温度': 'temp', '心率': 'hr', '收缩压': 'sbp',
                          '舒张压': 'dbp', '血氧': 'spo2', '步数': 'steps'})
    d['t'] = pd.to_datetime(d['t'], errors='coerce')
    d = d.dropna(subset=CORE + ['t', 'worker'])[['worker', 't', 'steps'] + CORE].drop_duplicates(['worker', 't'])
    info = {'rowsComplete': len(d)}
    if correct:
        sw = d.sbp < d.dbp
        info['swappedFixed'] = int(sw.sum())
        d.loc[sw, ['sbp', 'dbp']] = d.loc[sw, ['dbp', 'sbp']].values
        ok = d.temp.between(34, 40.5) & d.hr.between(35, 200) & d.sbp.between(70, 220) & d.dbp.between(40, 130) & (d.sbp > d.dbp)
        info['implausibleRemoved'] = int((~ok).sum())
        d = d[ok]
    else:  # as the paper: IQR filter per column (1.5 x IQR)
        for c in CORE:
            q1, q3 = d[c].quantile([.25, .75])
            d = d[d[c].between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))]
    d = d.sort_values(['worker', 't']).reset_index(drop=True)
    info.update(rows=len(d), workers=int(d.worker.nunique()))
    return d, info


def label(d: pd.DataFrame, info: dict) -> pd.DataFrame:
    for c in CORE:
        d[c + '_s'] = score(c, d[c].values)
    S = d[[c + '_s' for c in CORE]].values
    d['risk'] = S @ W
    km = KMeans(8, n_init=10, random_state=SEED).fit(S * W)  # five-dimensional weighted score vectors (paper III-D)
    d['cluster'] = km.labels_
    mean_risk = d.groupby('cluster').risk.mean().sort_values()
    rank = {c: i // 2 for i, c in enumerate(mean_risk.index)}  # two adjacent clusters per tier (Table 7)
    d['tier'] = d.cluster.map(rank)
    info['clusterRisk'] = {str(int(c)): round(float(r), 3) for c, r in mean_risk.items()}
    info['clusterToTier'] = {str(int(c)): t for c, t in rank.items()}
    info['tierShare'] = {TIERS[k]: round(float(v), 3) for k, v in d.tier.value_counts(normalize=True).sort_index().items()}
    # next reading of the same worker, within NEXT_MAX_MIN
    g = d.groupby('worker')
    d['next_tier'] = g.tier.shift(-1)
    d['gap_next'] = (g.t.shift(-1) - d.t).dt.total_seconds() / 60
    # history the model may use: change since the previous reading, mean of the last 3 readings
    for c in CORE:
        d[c + '_d'] = g[c].diff().fillna(0)
        d[c + '_m3'] = g[c].transform(lambda s: s.rolling(3, min_periods=1).mean())
    d['hour'] = d.t.dt.hour + d.t.dt.minute / 60
    d['steps_d'] = g.steps.diff().clip(lower=0).fillna(0)
    return d, km, rank


def weather(d: pd.DataFrame) -> pd.DataFrame:
    """Hourly air temperature, humidity, sun and wind at the sites (Open-Meteo archive, local time), joined by hour."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / 'weather.json'
    if not f.exists():
        r = httpx.get('https://archive-api.open-meteo.com/v1/archive', timeout=60, params={
            'latitude': 27.197, 'longitude': 118.066, 'start_date': d.t.min().date().isoformat(), 'end_date': d.t.max().date().isoformat(),
            'hourly': 'temperature_2m,relative_humidity_2m,shortwave_radiation,wind_speed_10m', 'timezone': 'Asia/Shanghai'})
        r.raise_for_status()
        f.write_text(r.text)
    h = json.loads(f.read_text())['hourly']
    w = pd.DataFrame({'hour_t': pd.to_datetime(h['time']), 'air_t': h['temperature_2m'], 'air_rh': h['relative_humidity_2m'],
                      'sun': h['shortwave_radiation'], 'wind': h['wind_speed_10m']})
    d['hour_t'] = d.t.dt.floor('h')
    d = d.merge(w, on='hour_t', how='left')
    for c in ('air_t', 'air_rh', 'sun', 'wind'):
        d[c] = d[c].fillna(d[c].median())
    return d


FEATURES = {
    'paper': CORE + [c + '_s' for c in CORE],                                         # raw values + clinical scores (paper)
    'history': CORE + [c + '_s' for c in CORE] + ['tier'] + [c + '_d' for c in CORE] + [c + '_m3' for c in CORE] + ['hour', 'steps_d'],
}
FEATURES['history+weather'] = FEATURES['history'] + ['air_t', 'air_rh', 'sun', 'wind']


def models():
    return {
        'Logistic Regression': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
        'Random Forest': lambda: RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced_subsample', n_jobs=-1, random_state=SEED),
        'XGBoost': lambda: XGBClassifier(max_depth=7, learning_rate=0.01, n_estimators=300, subsample=0.8, colsample_bytree=0.8,  # paper Table 8
                                         objective='multi:softprob', n_jobs=4, random_state=SEED, verbosity=0),
        'LightGBM': lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, class_weight='balanced', random_state=SEED, verbose=-1),
        'CatBoost': lambda: CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, auto_class_weights='Balanced', random_seed=SEED, verbose=0, thread_count=4),
        'MLP': lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=SEED)),
    }


def metrics(y, p, proba):
    out = {'macroF1': f1_score(y, p, average='macro', labels=range(4), zero_division=0),
           'balancedAcc': balanced_accuracy_score(y, p),
           'extremeRecall': recall_score(y == 3, p == 3, zero_division=0),
           'extremePrecision': precision_score(y == 3, p == 3, zero_division=0),
           # the dashboard alert: High or Extreme at the next reading
           'alertRecall': recall_score(y >= 2, p >= 2, zero_division=0),
           'alertPrecision': precision_score(y >= 2, p >= 2, zero_division=0)}
    if proba is not None:
        alert = proba[:, 2:].sum(1)
        out['alertAUC'] = roc_auc_score(y >= 2, alert) if len(set(y >= 2)) > 1 else float('nan')
        out['macroAUPRC'] = float(np.nanmean([average_precision_score(y == k, proba[:, k]) for k in range(4) if (y == k).any()]))
    return {k: round(float(v), 3) for k, v in out.items()}


def lowo(d: pd.DataFrame, feats: list[str]) -> dict:
    """Leave one worker out: each model is trained on the other workers, tested on the one left out (pooled predictions)."""
    data = d[(d.next_tier.notna()) & (d.gap_next <= NEXT_MAX_MIN)].copy()
    data['next_tier'] = data.next_tier.astype(int)
    workers = [w for w, n in data.worker.value_counts().items() if n >= 30]  # enough readings to score a worker
    res = {}
    # persistence: the tier stays as it is now
    y_all = data[data.worker.isin(workers)].next_tier.values
    res['Persistence (baseline)'] = {**metrics(y_all, data[data.worker.isin(workers)].tier.values, None), 'trainSec': 0}
    for name, make in models().items():
        ys, ps, probs, t0 = [], [], [], time.time()
        for w in workers:
            tr, te = data[data.worker != w], data[data.worker == w]
            m = make()
            m.fit(tr[feats].values, tr.next_tier.values)
            pr = np.zeros((len(te), 4))
            pr[:, m.classes_.astype(int) if hasattr(m, 'classes_') else range(4)] = m.predict_proba(te[feats].values)
            ys.append(te.next_tier.values), ps.append(pr.argmax(1)), probs.append(pr)
        res[name] = {**metrics(np.concatenate(ys), np.concatenate(ps), np.vstack(probs)), 'trainSec': round(time.time() - t0, 1)}
        print(f'  {name:22s} {res[name]}', flush=True)
    return {'samples': int(data.worker.isin(workers).sum()), 'workers': len(workers), 'models': res}


def main(final_only: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    if final_only:  # re-choose and refit from the saved comparison (no new LOWO runs)
        report = json.loads((OUT / 'model_comparison.json').read_text())
        d, info = load(True)
        d, km, rank = label(d, info)
        d = weather(d)
        return finish(report, d, km, rank, report['versions']['B_corrected'])
    report = {'title': 'Worker health-risk tier forecasting (Mou et al. 2026), model comparison',
              'task': f'tier at the next reading of the same worker, within {NEXT_MAX_MIN} min', 'validation': 'leave-one-worker-out',
              'versions': {}}
    best = None
    for version, correct in (('A_as_released', False), ('B_corrected', True)):
        d, info = load(correct)
        d, km, rank = label(d, info)
        d = weather(d)
        print(version, info, flush=True)
        v = {'data': info, 'featureSets': {}}
        for fs, feats in FEATURES.items():
            if version == 'A_as_released' and fs != 'paper':
                continue  # version A only reproduces the paper's setup
            print(f' {version} / {fs}', flush=True)
            v['featureSets'][fs] = lowo(d, feats)
        report['versions'][version] = v
        if correct:
            best = (d, km, rank, v)
    d, km, rank, v = best
    finish(report, d, km, rank, v)


def finish(report, d, km, rank, v):
    cands = []
    for fs, r in v['featureSets'].items():
        base = r['models']['Persistence (baseline)']
        for name, m in r['models'].items():
            if name.startswith('Persistence'):
                continue
            # fewer inputs win ties: a model that needs no weather feed has one less thing to fail in the field
            cands.append((m['macroF1'] - base['macroF1'] >= 0, m['alertAUC'], m['alertPrecision'], -len(FEATURES[fs]), m['macroF1'], fs, name))
    cands.sort(reverse=True)
    beats, auc, prec, _, f1, fs, name = cands[0]
    report['chosen'] = {'model': name, 'features': fs, 'beatsPersistenceOnMacroF1': beats, 'alertAUC': auc, 'alertPrecision': prec, 'macroF1': f1,
                        'rule': 'beats persistence on macro-F1 if any does; then highest alert AUC (High/Extreme at the next reading), '
                                'then alert precision (fewer false alarms), then fewer inputs'}
    print('chosen', report['chosen'], flush=True)
    # final model on all corrected data
    data = d[(d.next_tier.notna()) & (d.gap_next <= NEXT_MAX_MIN)]
    m = models()[name]()
    feats = FEATURES[fs]
    m.fit(data[feats].values, data.next_tier.astype(int).values)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': m, 'features': feats, 'kmeans': km, 'clusterToTier': {int(c): t for c, t in rank.items()},
                 'ahpWeights': W.tolist(), 'tiers': TIERS, 'nextMaxMin': NEXT_MAX_MIN,
                 'trainedOn': report['versions']['B_corrected']['data']}, MODEL_DIR / 'model.joblib')
    (OUT / 'model_comparison.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('saved', MODEL_DIR / 'model.joblib', OUT / 'model_comparison.json')


if __name__ == '__main__':
    import sys
    main(final_only='--final-only' in sys.argv)
