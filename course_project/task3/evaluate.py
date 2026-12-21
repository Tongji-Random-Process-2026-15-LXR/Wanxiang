"""Chronological rolling evaluation, including the exact public validation split."""
from pathlib import Path
import pandas as pd
import numpy as np
import solution as sol
import original
import json
D = Path(__file__).resolve().parent
OUT = D.parent / 'results/q3'
OUT.mkdir(exist_ok=True,parents=True)
MODES = ['physical','weather','week','markov']
def cases(df, start, span, step):
    for s,group in df.groupby('site'):
        for i in range(start,start+span-7,step):
            h=group.iloc[i*96:(i+7)*96]
            y=group.iloc[(i+7)*96:(i+8)*96]
            f=y.iloc[:,:5]
            assert len(h)==672 and len(y)==96 and h.time.max()<y.time.min()
            yield s,h,f,y.power_mw.to_numpy()
def evaluate(df, folds, dest=None):
    rows, details=[],[]
    for start,span,step in folds:
        train=df[df.time<df.time.min()+pd.Timedelta(days=start)]
        model=sol.fit(train)
        base=original.fit(train)
        if dest:
            obj=dict(annual=model['annual'],slope=model['slope'],sites=model['sites'])
            (OUT/f'fit_{start}.json').write_text(json.dumps(obj,default=lambda x:x.tolist(),indent=2))
        for s,h,f,y in cases(df,start,span,step):
            ctx=sol._prepared(model,h,f)
            preds={'naive':h.power_mw.to_numpy()[-96:],'ridge':original.predict(base,h,f)}
            preds.update({k:sol._variant(model,ctx,f,k) for k in MODES})
            assert np.allclose(sol.predict(model,h,f),preds['markov'])
            cap=f.capacity_mw.iloc[0]
            errs={k:100*np.mean(abs(v-y))/cap for k,v in preds.items()}
            rows.append(dict(fold=start,site=s,date=f.time.iloc[0].date(),prev=ctx[-1][-1],**errs))
            if dest=='public':
                details.append(pd.DataFrame(dict(site=s,time=f.time.to_numpy(),target=y,**preds)))
    a=pd.DataFrame(rows)
    if dest:
        a.to_csv(OUT/(dest+'.csv'),index=False)
        if details: pd.concat(details).to_csv(OUT/'predictions.csv',index=False)
    scores=list(preds)
    print(a.groupby('fold')[scores].mean().round(4))
    print(a.groupby('site')[scores].mean().round(4))
    print(a[scores].mean().round(4).to_string())
    return a
if __name__=='__main__':
    d=pd.read_csv(D/'train.csv',parse_dates=['time'])
    evaluate(d,[(i,48,1) for i in (141,189,237,285)],'rolling')
    evaluate(d,[(333,32,8)],'public')
