"""Archive of the v1 development check. Select a bandwidth on the first two time blocks."""
from evaluate import D,OUT,cases,np,pd
import previous as sol
from itertools import product

def main():
    df=pd.read_csv(D/'train.csv',parse_dates=['time'])
    res=[]
    for n in (141,189):
        train=df[df.time<df.time.min()+pd.Timedelta(days=n)]
        model=sol.fit(train)
        params=np.array(list(product([.045,.075,.12],[.009,.016,.026],[3.,5.,10.])))
        errs=[]
        for s,h,f,y in cases(df,n,48,1):
            site,u,env,r,z=sol._prepared(model,h,f)
            d2=np.einsum('ij,kj->ki',(model['F']-u)**2,params**(-2))
            w=np.exp(-.5*(d2-d2.min(1)[:,None]))*(site['T'][z[-1]]/model['freq'])[model['z']]
            w/=w.sum(1)[:,None]
            k=model['K'][(np.cumsum(w,axis=1)>=.5).argmax(1)]
            beta=(w*model['slope'][model['z']]).sum(1)
            ghi=k[:,None]*env + beta[:,None]*r
            p=sol._power(ghi,f.nwp_temp.to_numpy(),site['coef'])
            errs.append(abs(p-y/f.capacity_mw.iloc[0]).mean(1)*100)
        res.append(np.mean(errs,axis=0))
    tab=pd.DataFrame(params,columns=['k','rough','temp'])
    tab['block1'],tab['block2']=res
    tab['mean']=np.mean(res,axis=0)
    print(tab.sort_values('mean').round(4).head(10))
    tab.to_csv(OUT/'bandwidth.csv',index=False)
if __name__=='__main__': main()
