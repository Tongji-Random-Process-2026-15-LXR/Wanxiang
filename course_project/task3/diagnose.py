"""Post-hoc performance, uncertainty and nonoverlapping-window checks."""
from evaluate import D, OUT, SCORES, sol, pd, np

KEYS = ['fold', 'site', 'date']
TREES = ['extra_base', 'lgbm_base', 'extra_signal', 'lgbm_signal']


def comparisons(d, columns, block=7, repetitions=5000):
    """Resample dates in circular blocks within each fold, retaining all sites."""
    rng = np.random.default_rng(42)
    samples = []
    other = [name for name in columns if name != 'final']
    for _, group in d.groupby('fold'):
        dates = group.groupby('date')[columns].mean()
        gap = dates[other].sub(dates.final, axis=0).to_numpy()
        starts = rng.integers(0, len(gap), size=(repetitions, int(np.ceil(len(gap) / block)), 1))
        ix = (starts + np.arange(block)) % len(gap)
        samples.append(gap[ix.reshape(repetitions, -1)[:, :len(gap)]].mean(1))
    ci = np.quantile(np.mean(samples, axis=0), [.025, .975], axis=0)
    delta = d[other].sub(d.final, axis=0)
    tab = pd.DataFrame(dict(average_gap=delta.mean(), lower=ci[0], upper=ci[1],
                            wins=(delta > 0).sum(), n=len(d)))
    tab.index.name = 'comparator'
    return tab


def history_overlap_test(d):
    # Each phase uses only every eighth day, so the 7+1-day inputs do not overlap.
    parts = []
    for _, g in d.groupby(['fold', 'site']):
        a = g.sort_values('date').copy()
        a['phase'] = np.arange(len(a)) % 8
        parts.append(a)
    table = pd.concat(parts)
    for _, g in table.groupby(['site', 'phase']):
        assert (pd.to_datetime(g.date).sort_values().diff().dropna().dt.days >= 8).all()
    cols = ['ridge', 'previous', 'no_vol', 'markov', 'final']
    per_phase = table.groupby('phase')[cols].mean()
    per_phase['n'] = table.groupby('phase').size()
    return per_phase


def public_cases(public):
    # Day-of observations are joined for diagnostics only after prediction.
    data = pd.read_csv(D / 'train.csv', parse_dates=['time'])
    model = sol.fit(data[data.time < '2025-11-30'])
    results = pd.read_csv(OUT / 'predictions.csv')
    rows = []
    for r in public.itertuples():
        site = model['sites'][r.site]
        day = data[(data.site == r.site) & (data.time.dt.normalize() == pd.Timestamp(r.date))]
        pred = results[(results.site == r.site) & results.time.str.startswith(r.date)]
        b = sol._basis(day)
        shape = sol._shape(model['param'], np.array([site['index']]), b)
        peak = sol._dot(b, model['amp'])
        _, vol = sol._observations(sol._mat(day, 'lmd_ghi'), shape, peak, model['ob'])
        actual = sol._states(vol, model['centers'])[0]
        noon = pred[pred.time.str[11:16] == '12:00'].iloc[0]
        rows.append(dict(site=r.site, date=r.date, prev=r.prev, duration=r.duration,
                         state=r.state, p_low=r.p_low, p_var=r.p_var, p_high=r.p_high,
                         actual_proxy=actual, k_nwp=day.nwp_ghi.sum() / (peak[0] * shape.sum()),
                         k_obs=day.lmd_ghi.sum() / (peak[0] * shape.sum()),
                         noon_target=noon.target, noon_ridge=noon.ridge, noon_prev=noon.previous,
                         noon_final=noon.final, actual_MWh=pred.target.sum() / 4,
                         final_MWh=pred.final.sum() / 4))
    pd.DataFrame(rows).to_csv(OUT / 'proxy_cases.csv', index=False)


def main():
    early, rolling, public = [pd.read_csv(OUT / (name + '.csv'))
                              for name in ['early', 'rolling', 'public']]
    all_scores = pd.concat([early, rolling, public], ignore_index=True)
    cols = SCORES.copy()
    if (OUT / 'trees.csv').exists():
        trees = pd.read_csv(OUT / 'trees.csv')
        all_scores = all_scores.merge(trees, on=KEYS, validate='one_to_one', how='left')
        assert all_scores[TREES].notna().all().all()
        cols += TREES
    check = all_scores[all_scores.fold.isin((237, 285))]
    for df, prefix in [(check, 'check'), (rolling, 'all'), (public, 'public')]:
        df.groupby('site')[SCORES].mean().to_csv(OUT / (prefix + '_site.csv'))
        df.groupby('prev')[SCORES].mean().assign(n=df.groupby('prev').size()).to_csv(
            OUT / (prefix + '_states.csv'))
    groups = dict(early=[45, 93], development=[141, 189], check=[237, 285],
                  rolling=[141, 189, 237, 285], public=[333])
    panels = []
    for label, folds in groups.items():
        d = all_scores[all_scores.fold.isin(folds)]
        assert d.groupby('site').size().nunique() == 1
        panels.append(dict(split=label, n=len(d), **d[cols].mean().to_dict()))
    pd.DataFrame(panels).to_csv(OUT / 'summary.csv', index=False)
    all_scores.groupby('fold')[cols].mean().to_csv(OUT / 'folds.csv')
    for block in [7, 14]:
        out = 'paired.csv' if block == 7 else 'paired14.csv'
        comparisons(check, cols, block).to_csv(OUT / out)
    history_overlap_test(check).to_csv(OUT / 'nonoverlap.csv')
    public_cases(public)
    print(pd.read_csv(OUT / 'paired.csv', index_col=0).round(5))


if __name__ == '__main__':
    main()
