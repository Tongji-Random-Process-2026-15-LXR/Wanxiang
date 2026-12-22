"""Chronological comparisons. The training prefix is fixed for each block."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import solution as sol
import original
import previous

D = Path(__file__).resolve().parent
OUT = D.parent / 'results/q3'
OUT.mkdir(exist_ok=True, parents=True)
EARLY = [(i, 48, 1) for i in (45, 93)]
ROLLING = [(i, 48, 1) for i in (141, 189, 237, 285)]
PUBLIC = [(333, 32, 8)]
MODES = ['physical', 'no_vol', 'daily', 'hard', 'mean', 'bound10', 'bound25',
         'weather', 'week', 'markov', 'final']
SCORES = ['naive', 'ridge', 'previous'] + MODES


def cases(df, start, span, step):
    for s, group in df.groupby('site'):
        for i in range(start, start + span - 7, step):
            h = group.iloc[i * 96:(i + 7) * 96]
            y = group.iloc[(i + 7) * 96:(i + 8) * 96]
            f = y[['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']]
            assert len(h) == 672 and len(y) == 96 and h.time.max() < f.time.min()
            yield s, h, f, y.power_mw.to_numpy()


def evaluate(df, folds, dest):
    rows, details = [], []
    for start, span, step in folds:
        train = df[df.time < df.time.min() + pd.Timedelta(days=start)]
        model = sol.fit(train)
        v1 = previous.fit(train)
        base = original.fit(train)
        (OUT / f'fit_{start}.json').write_text(
            json.dumps(model, default=lambda x: x.tolist(), indent=2) + '\n', encoding='utf-8')
        for s, h, f, y in cases(df, start, span, step):
            assert train.time.max() < h.time.min()
            ctx = sol._prepare(model, h, f)
            preds = {'naive': h.power_mw.to_numpy()[-96:],
                     'ridge': original.predict(base, h, f),
                     'previous': previous.predict(v1, h, f)}
            preds.update({name: sol._variant(model, ctx, name) for name in MODES})
            assert np.array_equal(sol.predict(model, h, f), preds['final'])
            assert np.isfinite(np.array(list(preds.values()))).all()
            probs = sol._posterior(model, ctx)
            z = ctx['z']
            run = int(np.cumprod(z[::-1] == z[-1]).sum())
            cap = f.capacity_mw.iloc[0]
            errs = {k: 100 * np.mean(abs(v - y)) / cap for k, v in preds.items()}
            rows.append(dict(fold=start, site=s, date=f.time.iloc[0].date(), prev=z[-1],
                             duration=run, level=ctx['daily'][0], log_vol=ctx['daily'][1],
                             temp_anomaly=ctx['daily'][2], p_low=probs[0], p_var=probs[1],
                             p_high=probs[2], state=probs.argmax(), **errs))
            if dest == 'public':
                details.append(pd.DataFrame(dict(site=s, time=f.time.to_numpy(),
                                                 target=y, **preds)))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / (dest + '.csv'), index=False)
    if details:
        pd.concat(details).to_csv(OUT / 'predictions.csv', index=False)
    print(dest)
    print(a.groupby('fold')[['ridge', 'previous', 'no_vol', 'markov', 'final']].mean().round(5))
    return a


if __name__ == '__main__':
    data = pd.read_csv(D / 'train.csv', parse_dates=['time'])
    for schedule, name in [(EARLY, 'early'), (ROLLING, 'rolling'), (PUBLIC, 'public')]:
        evaluate(data, schedule, name)
