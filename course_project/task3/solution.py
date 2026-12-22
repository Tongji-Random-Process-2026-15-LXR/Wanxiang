"""Day-ahead PV forecasts for the three simulated sites.

Only NumPy and the pandas data frames supplied by the evaluator are needed.
All parameters, including the day shape, transformation bounds and proxy-state
thresholds, are learned in fit. Each predict call is independent and read-only.
See README.md and research.md for the design, assumptions and validation.
"""
import numpy as np

N = 96
HOUR = np.arange(N) / 4
CLOCK = np.column_stack((np.cos(np.pi * HOUR / 12), np.sin(np.pi * HOUR / 12)))


def _mat(frame, name):
    return frame[name].to_numpy(float).reshape(-1, N)


def _basis(frame):
    angle = (frame.time.dt.dayofyear.to_numpy()[::N] - 1) * (2 * np.pi / 365)
    return np.column_stack((np.ones(len(angle)), np.cos(angle), np.sin(angle)))


def _ls(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _dot(x, y):
    return np.einsum('ij,j->i', x, y)


def _shape(param, sites, basis):
    # Each site has its own solar noon. Day length follows an annual harmonic.
    width = np.clip(_dot(basis, param[-6:-3]), 7, 17)
    phase = np.pi * (HOUR - param[sites, None]) / width[:, None]
    return np.maximum(0., np.cos(phase)) ** param[-3]


def _project(shape, ghi, anomaly):
    """Fit F = S (intercept + gain * T') with two coefficients per day.

    T' is the NWP temperature after removal of the common 24 h harmonic.
    The offset-corrected signal q is available for all 96 forecast slots.
    """
    weights = shape ** 2
    mass = weights.sum(1).clip(1.e-9)
    center = (weights * anomaly).sum(1) / mass
    level = (shape * ghi).sum(1) / mass
    spread = anomaly - center[:, None]
    x = spread * shape
    gain = (ghi * x).sum(1) / (x * x).sum(1).clip(1.e-9)
    q = spread + (level / gain.clip(20.))[:, None]
    error = level[:, None] * shape + gain[:, None] * x - ghi
    return q, error


def _fit_shape(sites, b, f, t):
    """Variable projection. Eliminate daily coefficients before Gauss-Newton."""
    lit = f > 0
    rise = lit.argmax(1)
    last = (N - 1) - lit[:, ::-1].argmax(1)
    noon = [np.mean((rise + last)[sites == i]) / 8 for i in np.unique(sites)]
    param = np.r_[noon, _ls(b, lit.sum(1) / 4), 1., _ls(CLOCK, t.mean(0))]

    def residual(p):
        s = _shape(p, sites, b)
        return _project(s, f, t - _dot(CLOCK, p[-2:]))[1].ravel()

    for _ in range(10):
        e = residual(param)
        steps = np.eye(len(param)) * 1.e-6
        jac = np.column_stack([residual(param + h) - e for h in steps]) / 1.e-6
        change = _ls(jac, -e)
        if np.linalg.norm(change) < 1.e-9:
            break
        for scale in (1., .5, .25, .125):
            trial = param + scale * change
            if trial[-3] > .4 and np.sum(residual(trial) ** 2) < np.sum(e ** 2):
                param = trial
                break
        else:
            break
    return param


def _minimize(func, left, right, steps):
    for _ in range(steps):
        a, b = (2 * left + right) / 3, (left + 2 * right) / 3
        if func(a) < func(b):
            right = b
        else:
            left = a
    return (left + right) / 2


def _envelope(basis, length, shape, observed):
    """Smallest average affine upper envelope as a function of daylight hours."""
    width = _dot(basis, length)
    centered = width - width.mean()
    peak = np.where(shape > .045, observed / shape.clip(1.e-3), 0.).max(1)
    slope = _minimize(lambda v: np.max(peak - v * centered), 0., 200., 32)
    coef = slope * length
    coef[0] += np.max(peak - slope * width)
    return coef


def _logit(x, bounds):
    lo, hi = bounds
    return np.log((x - lo).clip(1.e-5) / (hi - x).clip(1.e-5))


def _inverse(x, bounds):
    lo, hi = bounds
    return lo + (hi - lo) / (1 + np.exp(-np.clip(x, -40, 40)))


def _log_volatility(x, valid=None):
    increments = np.diff(x) ** 2
    if valid is None:
        variance = increments.mean(1)
    else:
        pairs = valid[:, :-1] & valid[:, 1:]
        variance = (increments * pairs).sum(1) / pairs.sum(1).clip(1)
    return .5 * np.log(variance.clip(1.e-10))


def _bounds(x, valid):
    """Choose logit support by a Gaussian increment quasi-likelihood.

    Profile out one variance per day. Count half the log Jacobian at each end
    of a retained increment. This is a variance stabilizer, not an iid claim.
    """
    pairs = valid[:, 1:] & valid[:, :-1]
    count = pairs.sum(1)
    low, high = x[valid].min(), x[valid].max()
    width = max(high - low, 1.e-6)

    def loss(lo, hi):
        left = np.log((x - lo).clip(1.e-10))
        right = np.log((hi - x).clip(1.e-10))
        jac = np.log(hi - lo) - left - right
        vol = _log_volatility(left - right, valid)
        return 2 * np.sum(count * vol) - np.sum((jac[:, 1:] + jac[:, :-1]) * pairs)

    lower, upper = low - .02 * width, high + .02 * width
    for _ in range(3):
        a = _minimize(lambda u: loss(low - width * np.exp(u), upper), -10., -1., 16)
        lower = low - width * np.exp(a)
        b = _minimize(lambda u: loss(lower, high + width * np.exp(u)), -10., -1., 16)
        upper = high + width * np.exp(b)
    return np.array([lower, upper])


def _centers(values):
    centers = np.quantile(values, [.15, .5, .85])
    for _ in range(30):
        label = np.argmin(abs(values[:, None] - centers), axis=1)
        update = np.array([values[label == i].mean() if np.any(label == i) else centers[i]
                           for i in range(3)])
        if np.allclose(update, centers, atol=1.e-9):
            break
        centers = update
    return centers


def _states(volatility, centers):
    # In order of rising increment volatility: bright/stable, dim, variable.
    nearest = np.argmin(abs(volatility[:, None] - centers), axis=1)
    return np.array([2, 0, 1])[nearest]


def _observations(ghi, shape, peak, bounds):
    ratio = ghi / (shape * peak[:, None]).clip(1.e-3)
    latent = _logit(ratio, bounds)
    return latent, _log_volatility(latent, shape > .045)


def _forecast_signal(shape, f, t, model, basis):
    anomaly = t - _dot(CLOCK, model['param'][-2:])
    q, _ = _project(shape, f, anomaly)
    h = _logit(q, model['fb'])
    temp = (anomaly - q).mean(1) - _dot(basis, model['season'])
    daily = np.column_stack((h.mean(1), _log_volatility(h), temp))
    return h, daily


def _durations(z):
    # Training runs never cross site boundaries. The last bin is 4 or more.
    counts = np.zeros((3, 4, 3))
    run = 0
    last = -1
    for current, nxt in zip(z[:-1], z[1:]):
        run = run + 1 if current == last else 1
        counts[current, min(run, 4) - 1, nxt] += 1
        last = current
    return counts


def _normalize(counts):
    smooth = counts + 1.
    return smooth / smooth.sum(axis=-1, keepdims=True)


def _persistence(h, z):
    # For an AR(1) fluctuation, Var(H[t+10]-H[t])/Var(H[t+1]-H[t])
    # equals 1+rho+...+rho^9. A pooled estimate avoids fitting 96 slopes.
    grid = np.linspace(.6, .995, 500)
    curve = np.sum(grid[:, None] ** np.arange(10), axis=1)
    estimates = []
    for j in range(3):
        seq = h[z == j]
        ratio = np.mean((seq[:, 10:] - seq[:, :-10]) ** 2) / np.mean(np.diff(seq) ** 2)
        estimates.append(np.interp(ratio, curve, grid))
    return np.mean(estimates)


def _level(h, rho):
    # Generalized least-squares mean under AR(1) dependence.
    return ((1 - rho) * h.sum(1) + rho * (h[:, 0] + h[:, -1])) / ((1 - rho) * N + 2 * rho)


def _experts(h, y, valid, z, daily, rho):
    level = _level(h, rho)
    x = np.stack((np.ones_like(h), np.broadcast_to(level[:, None], h.shape),
                  h - level[:, None]), axis=2)
    slopes = []
    for j in range(3):
        use = valid & (z == j)[:, None]
        slopes.append(_ls(x[use], y[use])[1])
    # Share the daily slope and let state-specific regressions fit the shape.
    common = np.mean(slopes)
    experts = []
    for j in range(3):
        use = valid & (z == j)[:, None]
        design, target = x[use], y[use]
        a, c = _ls(design[:, [0, 2]], target - common * design[:, 1])
        coef = np.array([a, common, c])
        err = target - _dot(design, coef)
        data = daily[z == j]
        cov = np.cov(data.T) + np.eye(data.shape[1]) * 1.e-10
        experts.append(dict(mu=data.mean(0), cov=cov, coef=coef, sd=err.std()))
    return experts


def fit(train):
    """Fit one immutable model using only the training prefix provided."""
    train = train.sort_values(['site', 'time'])
    names, ids = np.unique(train.site.to_numpy()[::N], return_inverse=True)
    ids = ids.ravel()
    b = _basis(train)
    f, t, g, u = [_mat(train, c) for c in ('nwp_ghi', 'nwp_temp', 'lmd_ghi', 'lmd_temp')]
    power = _mat(train, 'power_mw') / _mat(train, 'capacity_mw')
    param = _fit_shape(ids, b, f, t)
    shape = _shape(param, ids, b)
    amp = _envelope(b, param[-6:-3], shape, g)
    peak = _dot(b, amp)
    valid = shape > .045
    ob = _bounds(g / (shape * peak[:, None]).clip(1.e-3), valid)
    y, vol = _observations(g, shape, peak, ob)
    centers = _centers(vol)
    z = _states(vol, centers)
    anomaly = t - _dot(CLOCK, param[-2:])
    q, _ = _project(shape, f, anomaly)
    fb = _bounds(q, np.ones_like(q, dtype=bool))
    season = _ls(np.column_stack((b, z == 0, z == 2)), (anomaly - q).mean(1))[:3]
    model = dict(param=param, amp=amp, ob=ob, fb=fb, centers=centers, season=season)
    h, daily = _forecast_signal(shape, f, t, model, b)
    rho = _persistence(h, z)
    sites = {}
    pooled = np.zeros((3, 4, 3))
    for i, name in enumerate(names):
        mask = ids == i
        x = g[mask].ravel() / 1000
        design = np.column_stack((x, x * (u[mask].ravel() - 20) / 20, x ** 2))
        counts = _durations(z[mask])
        pooled += counts
        sites[name] = dict(index=i, power=_ls(design, power[mask].ravel()),
                           freq=_normalize(np.bincount(z[mask], minlength=3)),
                           trans=_normalize(counts.sum(1)))
    model.update(sites=sites, pooled=_normalize(pooled.sum(1)), duration=_normalize(pooled),
                 rho=rho, experts=_experts(h, y, valid, z, daily, rho))
    return model


def _history_states(model, site, history):
    b = _basis(history)
    shape = _shape(model['param'], np.full(len(b), site['index']), b)
    _, vol = _observations(_mat(history, 'lmd_ghi'), shape, _dot(b, model['amp']), model['ob'])
    return _states(vol, model['centers'])


def _prepare(model, history, forecast):
    site = model['sites'][forecast.site.iloc[0]]
    b = _basis(forecast)
    shape = _shape(model['param'], np.array([site['index']]), b)
    f, t = _mat(forecast, 'nwp_ghi'), _mat(forecast, 'nwp_temp')
    h, daily = _forecast_signal(shape, f, t, model, b)
    z = _history_states(model, site, history)
    return dict(site=site, z=z, daily=daily[0], h=h[0], shape=shape[0],
                env=shape[0] * _dot(b, model['amp'])[0], f=f[0], t=t[0],
                cap=float(forecast.capacity_mw.iloc[0]))


def _prior(model, context, mode):
    site, z = context['site'], context['z']
    trans = .5 * (site['trans'] + model['pooled'])
    if mode == 'weather':
        return site['freq']
    if mode == 'week':
        return trans[z].mean(0)
    if mode == 'markov':
        return trans[z[-1]]
    run = int(np.cumprod(z[::-1] == z[-1]).sum())
    return .5 * (trans[z[-1]] + model['duration'][z[-1], min(run, 4) - 1])


def _posterior(model, context, mode='final'):
    prior = _prior(model, context, mode)
    scores = []
    for expert in model['experts']:
        v = context['daily'] - expert['mu']
        cov = expert['cov']
        if mode == 'no_vol':
            v, cov = v[[0, 2]], cov[np.ix_([0, 2], [0, 2])]
        q = np.sum(v * np.linalg.solve(cov, v))
        scores.append(-.5 * (q + np.linalg.slogdet(cov)[1]))
    prob = prior * np.exp(np.array(scores) - np.max(scores))
    return prob / prob.sum()


def _median(prob, mu, sd):
    # A Gaussian mixture's median lies between the smallest and largest means.
    # Approximate each normal CDF using a cubic argument to tanh.
    left, right = mu.min(0), mu.max(0)
    for _ in range(20):
        mid = .5 * (left + right)
        a = np.clip((mid - mu) / sd[:, None].clip(1.e-8), -9, 9)
        cdf = .5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + .044715 * a ** 3)))
        small = np.sum(prob[:, None] * cdf, axis=0) < .5
        left = np.where(small, mid, left)
        right = np.where(small, right, mid)
    return .5 * (left + right)


def _power(g, t, coef):
    a, b, c = coef
    x = np.maximum(g, 0) / 1000
    return np.clip(x * (a + b * (t - 20) / 20 + c * x), 0, 1)


def _variant(model, context, mode='final'):
    """The study changes one ingredient at a time. Return MW in time order."""
    p = context
    if mode == 'physical':
        ghi = p['f']
    else:
        w = _posterior(model, p, mode)
        h = p['h']
        level = _level(h[None], model['rho'])[0]
        delta = np.zeros_like(h) if mode == 'daily' else h - level
        x = np.column_stack((np.ones(N), np.full(N, level), delta))
        mu = np.array([_dot(x, ex['coef']) for ex in model['experts']])
        sd = np.array([ex['sd'] for ex in model['experts']])
        if mode == 'hard':
            value = mu[w.argmax()]
        elif mode == 'mean':
            value = np.sum(mu * w[:, None], axis=0)
        else:
            value = _median(w, mu, sd)
        ghi = p['env'] * _inverse(value, model['ob'])
        if mode in ('bound10', 'bound25'):
            limit = (.10 if mode == 'bound10' else .25) * p['env']
            ghi = p['f'] + np.clip(ghi - p['f'], -limit, limit)
    ans = _power(ghi, p['t'], p['site']['power']) * p['cap']
    return np.where(p['f'] > 0, ans, 0.)


def predict(models, history, forecast):
    """Return exactly 96 finite capacity-bounded MW values in forecast order."""
    if not history.time.is_monotonic_increasing:
        history = history.sort_values('time')
    order = np.argsort(forecast.time.to_numpy())
    context = _prepare(models, history, forecast.iloc[order])
    return _variant(models, context)[np.argsort(order)]
