"""Paired time-block uncertainty, and post-hoc diagnostics. Does not fit on test labels."""
from evaluate import D,OUT,sol,pd,np
def main():
    a=pd.read_csv(OUT/'rolling.csv')
    x=pd.read_csv(OUT/'public.csv')
    tests=a[a.fold>=237].copy()
    cols=['naive','ridge','physical','weather','week','markov']
    for df,prefix in [(tests,'check'),(a,'all'),(x,'public')]:
        df.groupby('site')[cols].mean().to_csv(OUT/(prefix+'_site.csv'))
        df.groupby('prev')[cols].mean().assign(n=df.groupby('prev').size()).to_csv(OUT/(prefix+'_states.csv'))
    # Pair by date, keep all three sites together, circular seven-day blocks within each fold.
    rng=np.random.default_rng(42)
    boot=[]
    for _,fold in tests.groupby('fold'):
        byday=fold.groupby('date')[cols].mean()
        gap=byday[['ridge','weather','week']].sub(byday.markov,axis=0).to_numpy()
        indices=(rng.integers(0,len(gap),size=(5000,6,1))+np.arange(7))%len(gap)
        boot.append(gap[indices.reshape(5000,-1)[:,:len(gap)]].mean(1))
    ci=np.quantile(np.mean(boot,axis=0),[.025,.975],axis=0)
    tab=tests[['ridge','weather','week']].sub(tests.markov,axis=0).mean().to_frame('average_gap')
    tab['lower'],tab['upper']=ci
    tab.to_csv(OUT/'paired.csv')
    print(tab.round(5))
    data=pd.read_csv(D/'train.csv',parse_dates=['time'])
    m=sol.fit(data[data.time<'2025-11-30'])
    rows=[]
    for _,r in x.iterrows():
        s=r.site; d=data[(data.site==s)&(data.time.dt.strftime('%Y-%m-%d')==r.date)]
        param=m['sites'][s]
        f,_,_=sol._weather(d,m['annual'],param['temp'])
        u,_,_=sol._weather(d,m['annual'],param['temp'],'lmd_ghi')
        rows.append([s,r.date,r.prev,*f[0,:2],*u[0,:2],int(sol._state(*u[0,:2]))])
    pd.DataFrame(rows,columns=['site','date','prev','k_nwp','r_nwp','k_obs','r_obs','actual_proxy']).to_csv(OUT/'proxy_cases.csv',index=False)
if __name__=='__main__': main()
