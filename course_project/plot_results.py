"""Render the report exhibits from the saved predictions and fit statistics."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
fonts={f.name for f in font_manager.fontManager.ttflist}
face=next((n for n in ['Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC','SimHei','Source Han Sans CN','Arial Unicode MS'] if n in fonts),'DejaVu Sans')
ink,teal,amber,red,blue,muted='#142E4A','#007D76','#C5720B','#BD422C','#356AB2','#526A7C'
plt.rcParams.update({'font.family':[face,'DejaVu Sans'],'text.color':ink,'axes.labelcolor':muted,
        'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
        'axes.edgecolor':'#C8D1D8','font.size':11,'axes.unicode_minus':False,
        'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0,
        'axes.axisbelow':True, 'legend.frameon':False,'lines.linewidth':2.3})
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=260,facecolor='white',bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
def make(width=8.45,height=3.15):
    fig,ax=plt.subplots(figsize=(width,height))
    ax.grid(axis='y',lw=.6,color='#D9E2E8')
    return fig,ax
def clock(ax,d):
    loc=[0,16,32,48,64,80,95]
    ax.set_xticks(loc, pd.to_datetime(d.iloc[loc]).dt.strftime('%H:%M'))
    ax.set_xlim(-.5,95.5)
def legend(ax,n=3):
    ax.legend(ncol=n,loc='lower center',bbox_to_anchor=(.5,1),fontsize=10.8,columnspacing=1.6)
def plot_pvod():
    d=pd.read_csv(RES/'q2/joined.csv')
    w=pd.read_csv(RES/'q2/windows.csv')
    # Display the first test window. Select the second case by maximum naive MAE.
    a=d[d.origin==w.origin.iloc[0]]
    fig,ax=make()
    for col,l,c,ls in [('y','实测功率',ink,'-'),('SeasonalNaive','前日同期',amber,'--'),('AutoRidge','自动岭回归',teal,'-')]:
        ax.plot(a[col].to_numpy(),color=c,label=l,ls=ls)
    ax.set_ylabel('功率（原始单位）'); clock(ax,a.ds);legend(ax);save(fig,'01_window')
    fig,ax=make(height=3.35)
    for name,cn,c,m in [('low','变化小',teal,'o'),('mid','变化中等',blue,'s'),('high','变化大',amber,'^')]:
        g=w[w.scene==name]
        ax.scatter(g.delta,g.SeasonalNaive-g.AutoRidge,label=f'{cn}（{len(g)} 个窗口）',color=c,s=46,marker=m,edgecolors='white',linewidth=.7)
    ax.axhline(0,color=ink,lw=.9)
    ax.set_xlabel('相邻两日实测辐照度的平均绝对差（原始单位）')
    ax.set_ylabel('前日同期 MAE 减去岭回归 MAE')
    ax.set_ylim(-.355,.39);ax.set_xlim(0,210)
    ax.text(4,.315,'岭回归误差更低',color=teal,fontsize=10)
    ax.text(4,-.315,'前日同期误差更低',color=muted,fontsize=10)
    legend(ax);save(fig,'02_change')
    a=d[d.origin==w.loc[w.SeasonalNaive.idxmax(),'origin']]
    fig,(u,v)=plt.subplots(2,1,figsize=(8.55,4.22),sharex=True)
    for ax in [u,v]:
        ax.grid(axis='y',lw=.6,color='#D9E2E8')
        ax.axvline(47,ls=':',color=muted,lw=1.1)
    u.plot(a.lmd.to_numpy(),color=ink,label='本日实测');u.plot(a.prev_lmd.to_numpy(),color=amber,ls='--',label='前日同期')
    u.set_ylabel('总辐照度'); u.legend(loc='upper left',fontsize=10)
    v.plot(a.y.to_numpy(),color=ink,label='实测功率');v.plot(a.SeasonalNaive.to_numpy(),color=amber,ls='--',label='前日同期')
    v.plot(a.AutoRidge.to_numpy(),color=teal,label='自动岭回归');v.legend(loc='upper left',fontsize=9.8)
    v.set_ylabel('功率');clock(v,a.ds);fig.subplots_adjust(hspace=.14);save(fig,'03_may13')
    e=d[d.lmd.eq(0)]
    pd.DataFrame([{'method':m,'count':len(e),'mean_abs_pred':e[m].abs().mean(),'max_abs_pred':e[m].abs().max()} for m in ['SeasonalNaive','AutoRidge','AutoRandomForest','AutoLGBM']]).to_csv(RES/'q2/dark.csv',index=False)
def plot_student():
    fit=json.loads((RES/'q3/fit_333.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(8.8,2.56))
    cmap=colors.LinearSegmentedColormap.from_list('sky',['#F4F7FA','#A9D9D4','#007165','#033D4C'])
    for pos,(ax,(name,station)) in enumerate(zip(axes,fit['sites'].items())):
        mat=np.array(station['trans'])
        ax.imshow(mat,cmap=cmap,vmin=0,vmax=.9)
        labels=['低照','波动','高稳']
        ax.set_xticks([0,1,2],labels,fontsize=10)
        ax.set_yticks([0,1,2],labels,fontsize=10)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f'{mat[i,j]*100:.1f}%',ha='center',va='center',fontsize=10.6,color='white' if mat[i,j]>.49 else ink)
        ax.set_title('场站 '+name,pad=8,fontsize=12)
    fig.subplots_adjust(wspace=.38);save(fig,'04_transition')
    p=pd.read_csv(RES/'q3/predictions.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.9,3.15),sharey=True)
    for ax,dt,txt in zip(axes,['2025-12-07','2025-12-15'],
                         ['12 月 7 日，修正了高估','12 月 15 日，仍然高估']):
        sample=p[(p.site=='C')&p.time.str.startswith(dt)]
        for col,label,c,ls,lw in [('target','实测功率',ink,'-',2.6),
                ('ridge','原始岭回归',amber,'--',1.75), ('previous','旧版相似日',blue,':',2.4),
                ('final','新版三状态',teal,'-',2.15)]:
            ax.plot(sample[col].to_numpy(),label=label,lw=lw,color=c,ls=ls)
        ax.axvline(48,ls=':',lw=.95,color=muted,zorder=0)
        ax.set_title(txt,fontsize=11.7,pad=8)
        ax.set_xlim(23,77);ax.set_xticks([24,40,56,72],['06:00','10:00','14:00','18:00'])
        ax.set_ylim(-.25,15);ax.grid(axis='y',lw=.6,color='#D9E2E8')
    axes[0].set_ylabel('C 站功率（MW）')
    fig.subplots_adjust(wspace=.13)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,
               bbox_to_anchor=(.5,.997),fontsize=10.5,columnspacing=1.5)
    save(fig,'05_examples')
    raw=pd.read_csv(RES/'q3/rolling.csv')
    comp=raw[raw.fold>=237].groupby('date')[['previous','final']].mean()
    fig,ax=make(height=2.65)
    gap=comp.previous-comp.final
    ax.bar(np.arange(len(gap)),gap,color=np.where(gap>0,teal,red),width=.85)
    ax.axhline(0,color=ink,lw=.8);ax.axvline(40.5,color=muted,ls=':',lw=1.1)
    loc=[0,12,24,36,45,57,69,81]
    ax.set_xticks(loc,[comp.index[i][5:] for i in loc]);ax.set_xlim(-1,82)
    ax.set_ylabel('旧版减新版（百分点）')
    ax.set_xlabel('预测日期（2025 年，虚线分隔两个复核时段）')
    print('Positive dates',int((gap>0).sum()),len(gap),'range',gap.min(),gap.max())
    save(fig,'06_daily')
    # Same prefix as the public driver; the scatter contains only training days.
    from task3 import solution as sol
    data=pd.read_csv(ROOT/'task3/train.csv',parse_dates=['time'])
    train=data[data.time<'2025-11-30'].sort_values(['site','time'])
    model=sol.fit(train)
    b=sol._basis(train); ids=np.unique(train.site.to_numpy()[::96],return_inverse=True)[1].ravel()
    shape=sol._shape(model['param'],ids,b)
    h,daily=sol._forecast_signal(shape,sol._mat(train,'nwp_ghi'),sol._mat(train,'nwp_temp'),model,b)
    _,v=sol._observations(sol._mat(train,'lmd_ghi'),shape,sol._dot(b,model['amp']),model['ob'])
    z=sol._states(v,model['centers'])
    fig,ax=make(8.65,3.35)
    for j,label,c,marker in [(0,'低照',blue,'o'),(1,'波动',amber,'^'),(2,'高稳',teal,'s')]:
        ix=z==j
        ax.scatter(daily[ix,0],np.exp(daily[ix,1]),label=f'{label}（{ix.sum()} 站日）',
                   c=c,marker=marker,s=15,alpha=.76,lw=.2,edgecolors='white')
    ax.set_ylim(.098,.302)
    ax.set_yticks([.10,.14,.18,.22,.26,.30])
    ax.set_ylabel('预报信号相邻差的均方根')
    ax.set_xlabel('预报信号日均值（经 logit 变换）')
    legend(ax,3);save(fig,'08_signal')
    ci=pd.read_csv(RES/'q3/paired.csv',index_col=0)
    keys=['no_vol','bound10','daily','weather','week','hard','markov']
    labels=['去掉预报波动量','订正上限为 10%','去掉日内偏差','只用本站长期频率','七日转移等权','只选概率最高状态','去掉持续天数']
    fig,ax=plt.subplots(figsize=(8.5,3.28))
    ax.axvline(0,color=ink,lw=.9)
    for j,key in enumerate(keys):
        row=ci.loc[key];x=row.average_gap
        c=teal if row.lower>0 else muted
        ax.plot([row.lower,row.upper],[j,j],lw=2.2,color=c,solid_capstyle='round')
        ax.plot(x,j,'o',color=c,ms=7,mec='white',mew=.75)
        ax.text(.595,j,f'{x:+.3f}',color=c,va='center',ha='left',fontsize=10)
    ax.set_yticks(range(len(keys)),labels)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(-.1,.61,.1));ax.set_xlim(-.14,.705)
    ax.grid(axis='x',lw=.6,color='#D9E2E8')
    ax.set_xlabel('对照组 nMAE 减去完整模型 nMAE（百分点）')
    save(fig,'09_ablation')
    f=pd.read_csv(ROOT/'task3/train.csv')
    g=f[(f.site=='A')&(f.time>='2025-05-26')&(f.time<'2025-06-03')]
    fig,ax=make(height=2.35)
    ax.plot(np.arange(672),g.power_mw.to_numpy()[:672],color=teal,lw=1.65,label='历史实测')
    ax.plot(np.arange(672,768),g.power_mw.to_numpy()[672:],color=amber,lw=1.8,label='预测目标（回看）')
    ax.axvspan(671.5,768,color='#FCE8CA',alpha=.5,zorder=-3)
    ax.set_xticks(np.arange(48,768,96),[s[5:10] for s in g.time.iloc[::96]])
    ax.set_ylabel('功率（MW）');ax.set_xlim(0,768);ax.set_ylim(-.12,6.5)
    legend(ax,2);save(fig,'07_path')
if __name__=='__main__':
    plot_pvod()
    plot_student()
