"""Check Figs. S2 and S3: project the KOH Stage-1 tables onto the axes of the published vector panels."""
import numpy as np, pandas as pd, fitz
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
K=R/'workflow/source_data/koh_stage1'
P=R/'workflow'
def curves(panel,drawing_list,rect,xv,yv,predicted,log=False):
    a=rect;xt=[];yt=[];paths=[];bars=[]
    for h in drawing_list:
        items=h['items']
        if not h['color'] or items[0][0]!='l': continue
        _,u,v=items[0]
        if len(items)==1 and max(h['color'])<.12:
            if a.x0-.03<=u.x<=a.x1+.03 and abs(u.x-v.x)<.01 and abs(u.y-a.y1)<.03 and 2<abs(u.y-v.y)<4:xt.append(u.x)
            if a.y0-.03<=u.y<=a.y1+.03 and abs(u.y-v.y)<.01 and abs(u.x-a.x0)<.03 and 2<abs(u.x-v.x)<4:yt.append(u.y)
        if not a.contains(u):continue
        if len(items)==len(predicted[0][0])-1 and all(i[0]=='l' for i in items):
            paths.append(np.array([u]+[i[2] for i in items]))
        if len(items)==1 and abs(u.x-v.x)<1e-4 and u.y!=v.y:
            bars.append([u.x,min(u.y,v.y),max(u.y,v.y)])
    assert len(xt)==len(xv) and len(yt)==len(yv)
    xf=np.poly1d(np.polyfit(xv,sorted(xt),1));yf=np.poly1d(np.polyfit(yv,sorted(yt,reverse=True),1))
    assert len(predicted)==len(paths)
    maxerr=0.; barerr=0.;n_bars=0
    for x,y,sem in predicted:
        px=xf(np.log10(x) if log else x);py=yf(np.log10(y) if log else y)
        errors=[np.abs(np.column_stack([px,py])-p).max() for p in paths]
        j=int(np.argmin(errors));maxerr=max(maxerr,float(errors[j]));paths.pop(j)
        if sem is not None:
            for vec in np.column_stack([px,yf(y+sem),yf(y-sem)]):
                err=np.abs(np.array(bars)-vec).max(axis=1)
                barerr=max(barerr,float(err.min()));bars.pop(int(err.argmin())); n_bars+=1
    print(panel,'max curve error / bar error (pt):',maxerr,barerr)
    return dict(panel=panel,series=len(predicted),points=sum(len(x[0]) for x in predicted),bars=n_bars,max_error_pt=maxerr,max_bar_error_pt=barerr)
def verify():
    res=[]
    c=pd.read_csv(K/'event_fate_commitment.csv')
    corr=pd.read_csv(K/'stage1_jump_autocorrelation.csv')
    mem=pd.read_csv(K/'stage1_memory.csv').sort_values('c_M')
    t=pd.read_csv(K/'stage1_transport.csv').sort_values('c_M')
    ref=pd.read_csv(P/'plots/main/data/conditions.csv').query("family=='KOH'").sort_values('concentration_M')
    assert np.allclose(t[['f_eff_mean','f_eff_sem']],ref[['f_eff_mean','f_eff_sem']],rtol=0,atol=1.e-12)
    assert np.allclose(c[['P_BH_mean','P_SH_mean','P_Fwd_mean']].sum(axis=1),1)
    def axes(stem):
        with fitz.open(P/'plots/supplementary/reference'/(stem+'_original.pdf')) as doc:ds=doc[0].get_drawings()
        boxes=[h['rect'] for h in ds if len(h['items'])==1 and h['items'][0][0]=='re' and h['rect'].width>40][1:]
        return ds,boxes
    ds,bb=axes('endpoint_time')
    for i,k in enumerate(['P_BH','P_SH','P_Fwd']):
        pred=[]
        for tau in (.2,.5,1.,2.):
            g=c[c.commitment_ps==tau].sort_values('c_M')
            assert len(g)==6
            pred.append((g.c_M,g[k+'_mean'],g[k+'_sem']))
        res.append(curves('S2'+ 'bcd'[i],ds,bb[i],[0,5,10,15],np.arange([5,6,9][i])*[.1,.1,.05][i],pred))
    ds,bb=axes('raw_memory')
    a=[];b=[];e=[]
    for name in t.system:
        g=corr[(corr.system==name)&(corr.k>0)].sort_values('k')
        x=g.k.to_numpy(); y=g.Ck_over_C0_mean.to_numpy()
        assert np.array_equal(x,np.arange(1,31))
        F=1+2*np.cumsum(y)
        np.testing.assert_allclose(np.mean(F[-2:]),mem.loc[mem.system==name,'cesaro_k30'].item(),rtol=0,atol=1e-11)
        a.append((x,y,g.Ck_over_C0_sem.to_numpy()));b.append((x,np.abs(y),None));e.append((x,F,None))
    d=[(t.c_M,t.f_eff_mean,t.f_eff_sem),(mem.c_M,mem.cesaro_k30,None)]
    for i,pred in enumerate([a,b,e,d]):
        tx=[[0,5,10,15,20,25,30],[0,1],[0,5,10,15,20,25,30],[0,5,10,15]][i]
        ty=[np.arange(-.75,1,.25),[-1,0],np.arange(-.75,1,.25),np.arange(1,7)*.01][i]
        res.append(curves('S3'+'abcd'[i],ds,bb[i],tx,ty,pred,i==1))
    out=pd.DataFrame(res)
    if out[['max_error_pt','max_bar_error_pt']].max().max()>.01:raise ValueError('Mismatch larger than 0.01 PDF points')
    return out
if __name__=='__main__':
    df=verify()
    if len(sys.argv)>1:df.to_csv(sys.argv[1],index=False)
