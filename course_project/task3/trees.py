"""Optional tree controls, using only the same prefix and per-case inputs as solution.

These benchmarks need the parent project's full requirements. Neither the
teacher's driver nor solution.py imports scikit-learn or LightGBM.
"""
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor
from evaluate import np, pd, sol, D, OUT, EARLY, ROLLING, PUBLIC, cases


def features(model, ids, b, f, t, shape, h, temp, prev, enhanced):
    time = np.broadcast_to(np.arange(sol.N), f.shape)
    daily = [f.sum(1) / shape.sum(1), np.abs(np.diff(f, n=2)).sum(1) / f.sum(1),
             t.mean(1), t.std(1), b[:, 1], b[:, 2], ids, prev]
    series = [shape, f, t, time]
    if enhanced:
        level = sol._level(h, model['rho'])
        daily.extend([level, 2 * sol._log_volatility(h), temp])
        series.extend([h - level[:, None], h])
    return np.stack(series + [np.broadcast_to(x[:, None], f.shape) for x in daily], axis=2)


def training_rows(model, train, enhanced):
    train = train.sort_values(['site', 'time'])
    _, ids = np.unique(train.site.to_numpy()[::96], return_inverse=True)
    ids = ids.ravel()
    b = sol._basis(train)
    shape = sol._shape(model['param'], ids, b)
    peak = sol._dot(b, model['amp'])
    f, t, g, power, cap = [sol._mat(train, key) for key in
                           ('nwp_ghi', 'nwp_temp', 'lmd_ghi', 'power_mw', 'capacity_mw')]
    h, daily = sol._forecast_signal(shape, f, t, model, b)
    latent, vol = sol._observations(g, shape, peak, model['ob'])
    prev = np.roll(sol._states(vol, model['centers']), 1)
    # Exclude each site's first day. Its rolled previous day belongs to another site.
    keep = np.r_[False, ids[1:] == ids[:-1]][:, None] & (shape > .02)
    xx = features(model, ids, b, f, t, shape, h, daily[:, 2], prev, enhanced)
    env = peak[:, None] * shape
    y = (power / cap)[keep] if not enhanced else latent[keep]
    return pd.DataFrame(xx[keep]), y, env[keep] if enhanced else None


def predict_features(model, ctx, f, enhanced):
    return features(model, np.array([ctx['site']['index']]), sol._basis(f),
                    ctx['f'][None], ctx['t'][None], ctx['shape'][None], ctx['h'][None],
                    ctx['daily'][[2]], ctx['z'][[-1]], enhanced)[0]


def run(df):
    records = []
    for n, span, step in EARLY + ROLLING + PUBLIC:
        train = df[df.time < df.time.min() + pd.Timedelta(days=n)]
        model = sol.fit(train)
        batch, rows, targets = [], [], []
        for s, history, forecast, truth in cases(df, n, span, step):
            batch.append((sol._prepare(model, history, forecast), forecast))
            rows.append(dict(fold=n, site=s, date=forecast.time.iloc[0].date()))
            targets.append(truth / forecast.capacity_mw.iloc[0])
        result = pd.DataFrame(rows)
        for enhanced in [False, True]:
            x, y, weight = training_rows(model, train, enhanced)
            x_test = pd.DataFrame(np.vstack([predict_features(model, p, f, enhanced)
                                             for p, f in batch]))
            if not np.isfinite(x.values).all() or not np.isfinite(x_test.values).all():
                raise ValueError('Non-finite tree feature')
            estimators = {
                'extra': ExtraTreesRegressor(n_estimators=100, min_samples_leaf=12,
                                            max_features=.8, random_state=42, n_jobs=2),
                'lgbm': LGBMRegressor(objective='regression_l1', n_estimators=120,
                                      learning_rate=.06, num_leaves=12, min_child_samples=100,
                                      random_state=42, n_jobs=2, verbosity=-1, force_col_wise=True)
            }
            for method, estimator in estimators.items():
                estimator.fit(x, y, sample_weight=weight)
                pred = estimator.predict(x_test).reshape(-1, 96)
                if enhanced:
                    ratio = sol._inverse(pred, model['ob'])
                    pred = np.array([sol._power(p['env'] * r, p['t'], p['site']['power'])
                                     for (p, _), r in zip(batch, ratio)])
                daylight = np.array([p['f'] > 0 for p, _ in batch])
                pred = np.where(daylight, pred.clip(0, 1), 0)
                assert np.isfinite(pred).all()
                result[method + ('_signal' if enhanced else '_base')] = (
                    np.mean(abs(pred - np.array(targets)), axis=1) * 100)
        records.append(result)
    results = pd.concat(records, ignore_index=True)
    results.to_csv(OUT / 'trees.csv', index=False)
    print(results.groupby('fold').mean(numeric_only=True).round(5))


if __name__ == '__main__':
    run(pd.read_csv(D / 'train.csv', parse_dates=['time']))
