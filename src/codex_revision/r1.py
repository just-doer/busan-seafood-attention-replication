"""R1: implement the revision summary independently using public data loaders.

Choices not fully specified in the summary: sample SD (ddof=1), linear
quantiles, within-confirmation adjacent trades at most seven calendar days
apart, log-volume centered by series, and PanelOLS default finite-sample
covariance corrections. These choices are disclosed in the review.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import t
from linearmodels.panel import PanelOLS

from src.loader import load, load_confirm, verify_confirm_hash

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/revision/codex'
REF = ROOT / 'results/revision'
STATUS = '사후(post hoc) 탐색 분석의 독립 재현'
SERIES = ['abn_search', 'abn_news']


def check_hashes():
    hashes = verify_confirm_hash()
    if len(hashes) != 7 or not all(hashes.values()):
        raise RuntimeError('Expected seven matching confirmation hashes')
    return hashes


def event_mask(dates):
    dates = pd.Series(pd.to_datetime(dates))
    mask = pd.Series(False, index=dates.index)
    for event in ['2023-07-04', '2023-08-24']:
        mask |= (dates - pd.Timestamp(event)).abs().dt.days.le(7)
    return mask.to_numpy()


def dispersion(discovery, confirm):
    scales = discovery[SERIES].std(ddof=1)
    rows = []
    for scope, frame in [('confirm_outside_event_windows', confirm.loc[~event_mask(confirm.date)]),
                         ('confirm_all', confirm)]:
        for col in SERIES:
            v = frame[col].dropna()
            q = v.quantile([.01, .05, .25, .5, .75, .95, .99])
            sd, iqr = v.std(ddof=1), q.loc[.75] - q.loc[.25]
            rows.append(dict(analysis_status=STATUS, scope=scope, attention=col,
                             n_days=len(v), sd=sd, iqr=iqr, p01=q.loc[.01],
                             p05=q.loc[.05], p25=q.loc[.25], median=q.loc[.5],
                             p75=q.loc[.75], p95=q.loc[.95], p99=q.loc[.99],
                             min=v.min(), max=v.max(), sd_discovery=scales[col],
                             sd_ratio_to_discovery=sd/scales[col],
                             iqr_ratio_to_discovery_sd=iqr/scales[col]))
    return scales, pd.DataFrame(rows)


def prices():
    p = load_confirm('panel_species_daily', columns=[
        'date', 'sample', 'species_code', 'state_code', 'main_set', 'price_kg', 'kg'])
    p = p.loc[p.main_set.eq('Y')].copy()
    assert not p.duplicated(['date', 'species_code', 'state_code']).any()
    p['entity'] = p.species_code + '_' + p.state_code
    p = p.sort_values(['entity', 'date'])
    p['logp'] = np.log(p.price_kg.where(p.price_kg.gt(0)))
    p['logkg'] = np.log(p.kg.where(p.kg.gt(0)))
    p['dlogp'] = p.groupby('entity').logp.diff()
    p['gap'] = p.groupby('entity').date.diff().dt.days
    p['vol_shock'] = p.logkg - p.groupby('entity').logkg.transform('mean')
    p = p.loc[p.gap.between(1, 7) & ~event_mask(p.date)].copy()
    return p


def fit(p, attention, scales, model, quantiles):
    a = attention.set_index('date')[SERIES].sort_index()
    assert not a.index.duplicated().any()
    a = a.reindex(pd.date_range(a.index.min(), a.index.max(), freq='D'))
    cutoffs = {}
    if quantiles is not None:
        for col in SERIES:
            lo, hi = a.loc['2023-01-01':'2025-12-31', col].quantile(quantiles)
            cutoffs[col] = [float(lo), float(hi)]
            a[col] = a[col].clip(lo, hi)
    features = pd.DataFrame(index=a.index)
    lagcols = []
    for col in SERIES:
        for lag in range(8):
            name = f'{col}_l{lag}'
            features[name] = a[col].shift(lag) / scales[col]
            lagcols.append(name)
    frame = p.merge(features, left_on='date', right_index=True, validate='many_to_one')
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=['dlogp', 'vol_shock']+lagcols)
    frame = frame.set_index(['entity', 'date']).sort_index()
    x = frame[lagcols+['vol_shock']].copy()
    dates = frame.index.get_level_values('date')
    calendar = pd.DataFrame({'month': dates.month, 'weekday': dates.dayofweek}, index=frame.index)
    dummies = pd.get_dummies(calendar.astype('category'), drop_first=True, dtype=float)
    x = pd.concat([pd.Series(1., index=x.index, name='const'), x, dummies], axis=1)
    result = PanelOLS(frame.dlogp, x, entity_effects=True).fit(
        cov_type='clustered', cluster_entity=True, cluster_time=True)
    entities = frame.index.get_level_values('entity').nunique()
    ndates = dates.nunique()
    df = min(entities, ndates) - 1
    rows = []
    for col in SERIES:
        terms = [f'{col}_l{lag}' for lag in range(8)]
        beta = result.params.loc[terms].sum()
        se = np.sqrt(result.cov.loc[terms, terms].to_numpy().sum())
        lo, hi = beta + np.array([-1, 1]) * t.ppf(.95, df)*se
        p_tost = max(t.sf((beta+.005)/se, df), t.cdf((beta-.005)/se, df))
        rows.append(dict(analysis_status=STATUS, model=model, attention=col,
                         sum_beta=beta, se=se, ci90_lo=lo, ci90_hi=hi,
                         p_tost=p_tost, tost_pass_0_005=p_tost < .05,
                         min_equiv_bound=max(abs(lo), abs(hi)), n_obs=result.nobs,
                         n_series=entities, n_dates=ndates, df_t=df))
    return pd.DataFrame(rows).rename(columns={'tost_pass_0_005': 'tost_pass_0.005'}), cutoffs


def convert_units(main, dist):
    rows = []
    for _, row in main.iterrows():
        d = dist.loc[(dist.attention == row.attention) &
                     (dist.scope == 'confirm_outside_event_windows')].iloc[0]
        for unit, factor in [('(a) discovery 1 SD (reported)', 1.),
                             ('(b) confirm outside-window 1 SD', d.sd_ratio_to_discovery),
                             ('(c) confirm outside-window IQR', d.iqr_ratio_to_discovery_sd)]:
            lo, hi = row.ci90_lo*factor, row.ci90_hi*factor
            rows.append(dict(analysis_status=STATUS, attention=row.attention, unit=unit,
                             multiplier_vs_discovery_sd=factor, sum_beta=row.sum_beta*factor,
                             ci90_lo=lo, ci90_hi=hi, ci90_within_0_005=(lo > -.005 and hi < .005),
                             n_obs=row.n_obs))
    return pd.DataFrame(rows).rename(columns={'ci90_within_0_005': 'ci90_within_0.005'})


def compare(tables):
    rows = []
    keys = {'R1a_attention_dispersion': ['scope', 'attention'],
            'R1b_H4_units': ['attention', 'unit'],
            'R1c_H4_winsor': ['model', 'attention']}
    for name, data in tables.items():
        ref = pd.read_csv(REF / f'{name}.csv').set_index(keys[name])
        own = data.set_index(keys[name])
        assert set(ref.index) == set(own.index), name
        for key, refrow in ref.iterrows():
            for metric in ref.columns:
                if metric == 'analysis_status':
                    continue
                a, b = refrow[metric], own.loc[key, metric]
                if isinstance(a, (bool, np.bool_)):
                    diff = int(b) - int(a)
                else:
                    diff = float(b) - float(a)
                rows.append(dict(analysis=name, item=' | '.join(map(str, key)), metric=metric,
                                 claude=a, codex=b, difference=diff,
                                 reason='일치 (허용오차 1e-10)' if abs(diff) < 1e-10 else '수치 차이'))
    return pd.DataFrame(rows)


def main():
    before = check_hashes()
    discovery = load('attention_daily', columns=['date', 'sample']+SERIES)
    confirm = load_confirm('attention_daily', columns=['date', 'sample']+SERIES)
    scales, dist = dispersion(discovery, confirm)
    panel = prices()
    attention = pd.concat([discovery, confirm], ignore_index=True)
    fits, cutoffs = [], {}
    for model, q in [('no winsorizing (main)', None),
                     ('winsorized 1/99 (confirm-period quantiles)', [.01, .99]),
                     ('winsorized 5/95 (confirm-period quantiles)', [.05, .95])]:
        result, thresholds = fit(panel, attention, scales, model, q)
        fits.append(result)
        cutoffs[model] = thresholds
        print(model, result[['attention', 'sum_beta', 'se', 'p_tost', 'n_obs']].to_dict('records'), flush=True)
    tables = {'R1a_attention_dispersion': dist,
              'R1b_H4_units': convert_units(fits[0], dist),
              'R1c_H4_winsor': pd.concat(fits, ignore_index=True)}
    after = check_hashes()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        data.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    checks = compare(tables)
    checks.to_csv(OUT / 'r1_comparison.csv', index=False, encoding='utf-8-sig')
    (OUT / 'r1_manifest.json').write_text(json.dumps(dict(
        hashes_before=before, hashes_after=after, winsor_cutoffs=cutoffs,
        compared_cells=len(checks), max_abs_difference=float(checks.difference.abs().max())),
        indent=2, ensure_ascii=False), encoding='utf-8')
    print('R1 cells:', len(checks), 'max difference:', checks.difference.abs().max(), flush=True)


if __name__ == '__main__':
    main()
