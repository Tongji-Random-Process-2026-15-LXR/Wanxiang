"""Day-ahead PV. NumPy and pandas only. No disk I/O, fit-time state is read-only.

Proxy classes describe measured daily irradiance. They are not HMM labels.
The daily conditional median is corrected for within-day NWP variation.
"""
import numpy as np

SLOTS = 96

def _mat(df, col):
    return df[col].to_numpy(float).reshape(-1, SLOTS)

def _rowsum(x):
    return x.sum(axis=1)

def _ratio(x, y):
    return x / np.maximum(y, 1.e-9)

def _smoothness(x):
    return _ratio(_rowsum(np.abs(np.diff(x, n=2))), _rowsum(x))

def _basis(df):
    day = df.time.dt.dayofyear.to_numpy()[::SLOTS]
    p = 2*np.pi*(day-172)/365.25
    return np.column_stack((np.ones(len(day)), np.cos(p), np.sin(p)))

def _shape(ghi):
    on = ghi > 0
    start = on.argmax(1)
    width = np.maximum(1, on.sum(axis=1))
    phase = (np.arange(SLOTS)[None,:] - start[:,None] + .5) / width[:,None]
    return np.maximum(0.,np.sin(np.pi*phase))**1.18 * on

def _state(k, rough):
    # Low, variable, high-and-smooth. Applied to historical observations only.
    return np.where((rough < .075) & (k > .73), 2, np.where(k < .405, 0, 1))

def _coeff(g, temp, normalized_power):
    x = g.ravel()/1000
    design = np.column_stack((x,x*(temp.ravel()-20)/20,x*x))
    return np.linalg.lstsq(design, normalized_power.ravel(), rcond=None)[0]

def _power(g, t, coef):
    a,b,c = coef
    x = np.maximum(g,0)/1000
    return np.clip(x*(a + b*(t-20)/20 + c*x),0,1)

def _weather(df, annual, temp_coef, field='nwp_ghi'):
    g = _mat(df,field)
    b = _basis(df)
    envelope = _shape(g)*np.clip(np.einsum('ij,j->i',b,annual),430,1090)[:,None]
    k = _ratio(_rowsum(g), _rowsum(envelope))
    r = _smoothness(g)
    anomaly = _mat(df,'nwp_temp').mean(1) - np.einsum('ij,j->i',b,temp_coef)
    return np.column_stack((k, r, anomaly)), envelope, g-k[:,None]*envelope

def _transition(z):
    counts = np.ones((3,3))
    np.add.at(counts, (z[:-1],z[1:]), 1)
    return counts / counts.sum(axis=1,keepdims=True)

def fit(train):
    """One fit per evaluation. All statistics come from the supplied prefix."""
    sites = {s:d.sort_values('time') for s,d in train.groupby('site')}
    # Fit a common bright-day envelope over the annual cycle.
    obs = np.vstack([_mat(d,'lmd_ghi') for d in sites.values()])
    b = np.vstack([_basis(d) for d in sites.values()])
    peak = _ratio(_rowsum(obs),_rowsum(_shape(obs)))
    clear = (_smoothness(obs)<.06) & (peak>460)
    if clear.sum() < 8:
        clear = peak >= np.quantile(peak,.8)
    annual = np.linalg.lstsq(b[clear],peak[clear],rcond=None)[0]
    by_site, pool, devs = {}, [], []
    for s,d in sites.items():
        g = _mat(d,'lmd_ghi')
        power = _mat(d,'power_mw')/_mat(d,'capacity_mw')
        coef = _coeff(g, _mat(d,'lmd_temp'),power)
        temp_coef = np.linalg.lstsq(_basis(d),_mat(d,'nwp_temp').mean(1),rcond=None)[0]
        f,env,df = _weather(d,annual,temp_coef)
        k = _ratio(_rowsum(g),_rowsum(env))
        z = _state(k,_smoothness(g))
        prior = (np.bincount(z,minlength=3)+1)/(len(z)+3)
        by_site[s] = dict(coef=coef,temp=temp_coef,T=_transition(z),freq=prior)
        pool.append(np.column_stack((f,k,z)))
        devs.append((df,g-k[:,None]*env))
    rows = np.vstack(pool)
    z = rows[:,4].astype(int)
    dF, dG = (np.vstack(parts) for parts in zip(*devs))
    slopes = np.array([np.sum(dF[z==j]*dG[z==j]) / (np.sum(dF[z==j]**2)+1.)
                       for j in range(3)]).clip(0,1.5)
    order = np.argsort(rows[:,3])
    return dict(annual=annual,sites=by_site,F=rows[order,:3],K=rows[order,3],
                z=z[order],freq=(np.bincount(z,minlength=3)+1)/(len(z)+3),slope=slopes)

def _prepared(models,history,forecast):
    site = models['sites'][forecast.site.iloc[0]]
    f,env,res = _weather(forecast,models['annual'],site['temp'])
    obs,_,_ = _weather(history,models['annual'],site['temp'],'lmd_ghi')
    states = _state(obs[:,0],obs[:,1])
    return site,f[0],env[0],res[0],states

def _variant(models, prepared, forecast, mode='markov'):
    """Ablations use identical trained statistics and weather inputs."""
    site,f,env,res,states = prepared
    if mode == 'physical':
        ghi = forecast.nwp_ghi.to_numpy()
    else:
        bandwidth = np.array([.075, .009, 5.])
        d2 = np.sum(((models['F']-f)/bandwidth)**2,axis=1)
        kernel = np.exp(-.5*(d2-d2.min()))
        p = site['freq']
        if mode == 'markov':
            p = site['T'][states[-1]]
        elif mode == 'week':
            p = site['T'][states].mean(0)
        w = kernel * (p/models['freq'])[models['z']]
        w = w / w.sum()
        k = models['K'][np.searchsorted(np.cumsum(w),.5)]
        beta = np.sum(w*models['slope'][models['z']])
        ghi = k*env + beta*res
    return _power(ghi,forecast.nwp_temp.to_numpy(),site['coef'])*forecast.capacity_mw.to_numpy()

def predict(models,history,forecast):
    """Return 96 finite MW values, preserving the forecast row order."""
    return _variant(models,_prepared(models,history,forecast),forecast)
