"""Retrospective weather strata, scored only after all forecasts are frozen."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task1'))
from run_pvod import package, ROOT
sys.path.insert(0,str(package()))
sys.path.insert(0,str(package()/'examples'))
from pvod_split_pipeline import load_station
OUT=ROOT/'results/q2'
MODELS=['SeasonalNaive','AutoRidge','AutoRandomForest','AutoLGBM']

def main():
    d=load_station(package()/'dataset/PVOD/station00.csv').set_index('ds')
    change=d.lmd_totalirrad.diff(96).abs().rolling(96).mean()
    ref=change.iloc[:int(.6*len(d))].dropna()
    cuts=ref.quantile([1/3,2/3]).to_numpy()
    raw=pd.read_csv(OUT/'test_comparison_forecasts.csv',parse_dates=['ds','origin'])
    p=raw[raw.model.isin(MODELS)].copy()
    assert len(p)==32*96*4 and np.isfinite(p.y_pred).all()
    tab=p.pivot(index=['origin','ds','lead','y'],columns='model',values='y_pred').reset_index()
    assert not tab.isna().any().any()
    tab['lmd']=d.lmd_totalirrad.loc[tab.ds].to_numpy()
    tab['prev_lmd']=d.lmd_totalirrad.shift(96).loc[tab.ds].to_numpy()
    assert np.allclose(tab.SeasonalNaive,d.y.shift(96).loc[tab.ds])
    win=tab.groupby('origin').ds.max().to_frame('end')
    win['delta']=change.loc[win.end].to_numpy()
    win['scene']=np.array(['low','mid','high'])[np.searchsorted(cuts,win.delta)]
    win['scale']=[d.y.loc[:t].diff(96).abs().mean() for t in win.index]
    p=p.join(win,on='origin')
    p['mase']=p.absolute_error/p.scale
    tab=tab.join(win[['scene','delta']],on='origin')
    rows=[]
    scores=pd.read_csv(OUT/'test_comparison_scores.csv').set_index('model')
    for label in ['low','mid','high','all']:
        sub=p if label=='all' else p[p.scene==label]
        for name in MODELS:
            a=sub[sub.model==name]
            metrics=[a.absolute_error.mean(),np.sqrt(a.squared_error.mean()),a.mase.mean()]
            if label=='all':
                assert np.allclose(metrics,scores.loc[name,['mae','rmse','mean_mase']].to_numpy(float))
            rows.append([label,name,len(a)//96,*metrics])
    table=pd.DataFrame(rows,columns=['scene','model','windows','mae','rmse','mean_mase'])
    table.to_csv(OUT/'scenes.csv',index=False)
    tab.to_csv(OUT/'joined.csv',index=False)
    # Separate diagnostic for observed zero irradiance, after all forecasts.
    dark=tab[tab.lmd==0]
    assert len(dark)>0 and (dark.y==0).all()
    pd.DataFrame([dict(method=m,count=len(dark),mean_abs_pred=dark[m].abs().mean(),
                       max_abs_pred=dark[m].abs().max()) for m in MODELS]).to_csv(
        OUT/'dark.csv',index=False)
    w=win.join(p.pivot_table(index='origin',columns='model',values='absolute_error'))
    w.to_csv(OUT/'windows.csv')
    pd.DataFrame([dict(n=len(ref),q1=cuts[0],q2=cuts[1])]).to_csv(OUT/'cutoffs.csv',index=False)
    print('Training reference',len(ref),cuts)
    print(table.round(4).to_string(index=False))
    print(w.groupby('scene').delta.agg(['size','min','max']))
    print(w.nlargest(2,'SeasonalNaive'))
    # Test the equivalence of the shared models across the two runs.
    one=pd.read_csv(ROOT/'results/q1/test_comparison_forecasts.csv')
    for name in MODELS[:2]:
        assert np.allclose(one[one.model==name].y_pred,p[p.model==name].y_pred)
if __name__=='__main__': main()
