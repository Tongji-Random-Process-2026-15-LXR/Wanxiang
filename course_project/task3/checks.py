"""Verify the two evaluation paths on public records only. No hidden data needed."""
import sys, tempfile, shutil, subprocess, pickle, hashlib
from evaluate import D, OUT, cases, sol, pd, np

def main():
    df=pd.read_csv(D/'train.csv',parse_dates=['time'])
    assert not df.isna().any().any()
    assert df.groupby('site').size().eq(365*96).all()
    assert df.groupby('site').time.diff().dropna().eq(pd.Timedelta('15min')).all()
    train=df[df.time<'2025-11-30']
    model=sol.fit(train)
    frozen=pickle.dumps(model)
    reference=pd.read_csv(OUT/'predictions.csv')
    hist=[];fore=[];preds={};ys={}
    for idx,(s,h,f,y) in enumerate(cases(df,333,32,8)):
        cid=s+str(idx).zfill(2)
        assert 'power_mw' not in f and 'lmd_ghi' not in f and 'lmd_temp' not in f
        v=sol.predict(model,h.copy(),f.copy())
        assert v.shape==(96,) and np.isfinite(v).all()
        assert np.all((0<=v)&(v<=f.capacity_mw.to_numpy()))
        assert np.all(v[f.nwp_ghi.to_numpy()==0]==0)
        assert np.allclose(reference.final.iloc[96*idx:96*(idx+1)],v)
        assert np.array_equal(sol.predict(model,h.iloc[::-1],f.iloc[::-1]),v[::-1])
        assert np.array_equal(sol.predict(model,h,f),v)
        hist.append(h.assign(case_id=cid))
        fore.append(f.assign(case_id=cid))
        preds[cid]=v;ys[cid]=y
    for h,f in zip(hist[::-1],fore[::-1]):
        assert np.array_equal(sol.predict(model,h.drop(columns='case_id'),f.drop(columns='case_id')),preds[h.case_id.iloc[0]])
    assert frozen==pickle.dumps(model)
    # Use the original CLI in a disposable directory. Withhold the last 32 days.
    with tempfile.TemporaryDirectory() as t:
        for name in ['run.py','solution.py']:
            shutil.copy(D/name,t)
        train.to_csv(t+'/train.csv',index=False)
        pd.concat(hist[::-1]).to_csv(t+'/history.csv',index=False)
        pd.concat(fore[::-1]).to_csv(t+'/forecast.csv',index=False)
        subprocess.run([sys.executable,'run.py','.', 'out.csv'],cwd=t,check=True)
        out=pd.read_csv(t+'/out.csv')
        assert len(out)==1152
        for k,v in preds.items():
            assert np.allclose(out[out.case_id==k].prediction_mw,v)
    # A pairwise recalculation also checks the original BLAS dot products.
    for s,group in train.groupby('site'):
        x=group.nwp_ghi.to_numpy()/1000
        y=(group.power_mw/group.capacity_mw).to_numpy()
        coeff=np.sum(x*y)/(np.sum(x*x)+1.)
        for h,f in zip(hist,fore):
            if s!=f.site.iloc[0]:continue
            a=reference[(reference.site==s)&(reference.time==str(f.time.iloc[0]))]
            k=a.index[0]
            val=np.clip(coeff*f.nwp_ghi.to_numpy()/1000,0,1)*f.capacity_mw.to_numpy()
            np.testing.assert_allclose(reference.ridge.iloc[k:k+96],val,rtol=0,atol=1.e-10)
    full=sol.fit(df)
    for h,f in zip(hist,fore):
        # Exercise the full-year fit and next-year dates without scoring reused inputs.
        h=h.copy();f=f.copy()
        h.time+=pd.Timedelta(days=365);f.time+=pd.Timedelta(days=365)
        v=sol.predict(full,h,f)
        assert v.shape==(96,) and np.isfinite(v).all()
    print('PASS: all 1152 ridge values independently recomputed within 1e-10 MW')
    print('PASS: public data grid, CLI replay, 12 cases x 96, bounds, night, reversed rows and cases, immutable fit, full-fit smoke test')
    print('run.py sha256',hashlib.sha256((D/'run.py').read_bytes()).hexdigest())

if __name__=='__main__': main()
