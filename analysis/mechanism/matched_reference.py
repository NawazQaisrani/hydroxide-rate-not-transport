#!/usr/bin/env python3
"""Physical-time structural MSD and independent self term on identical windows.
No pair-survival approximation and no event-lag cutoff enters these quantities.
"""
import argparse,json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from mechanism.core import *


def window_sums(R,Q,active,epoch,lag,stride):
 n=len(R);i=np.arange(0,n-lag,stride);j=i+lag
 if not len(i):return None
 valid=active[i]&active[j]&(epoch[i]==epoch[j])
 if not valid.any():return None
 dr=R[j]-R[i];selfterm=Q[j]-Q[i]
 require((selfterm[valid]>=-1e-7).all(),'Negative matched self term')
 msd=np.sum(dr*dr,axis=2)
 return dict(n_windows=int(valid.sum()),MSD_A2=float(msd[valid].mean()),
             Q_self_A2=float(selfterm[valid].mean()),mutual_A2=float((msd-selfterm)[valid].mean()))


def run(folder,out,lags=None,stride=20):
 require(not out.exists(),'Matched output exists')
 c=json.loads((folder/'condition.json').read_text());done=json.loads((folder/'DONE.json').read_text())
 require(not done['pilot'],'Matched transport requires a full run, not a truncated pilot')
 require(stride>=1,'Origin stride must be positive')
 e=pd.read_csv(folder/'events.csv.gz');blocks=pd.read_csv(folder/'blocks.csv')
 require(len(blocks)>0,'No complete blocks')
 dt=c['dt_ps'];lags=lags if lags is not None else [1,2,5,10,15,20,30,40,50,70,100,150,200,300,400,500]
 require(all(0<t<c['block_ps'] for t in lags),'Lag must be inside a block')
 h5=h5py.File(c['cache'],'r') if c['environment']=='AEM' else None
 eq=None
 if h5 is None:
  cadence=done['probe_stride_frames']
  require(stride%cadence==0,'KOH origin stride must be a multiple of the saved probe stride')
  require(all(int(round(t/dt))%cadence==0 for t in lags),'KOH requested lags must lie on the saved probe grid')
  eq=pd.read_csv(folder/'equilibrium.csv.gz',usecols=['block','frame','walker','Rveh_x','Rveh_y','Rveh_z'])
 rows=[]
 try:
  for b in blocks.itertuples():
   n=int(b.stop-b.start);nw=c['n_defects'];q=np.zeros((n,nw))
   sub=e[(e.frame>=b.start)&(e.frame<b.stop)]
   local=(sub.frame.to_numpy(int)-int(b.start));w=sub.walker.to_numpy(int);v=sub[VEC].to_numpy(float)
   np.add.at(q,(local,w),np.einsum('ij,ij->i',v,v));q=np.cumsum(q,axis=0)
   if h5 is None:
    r=np.zeros((n,nw,3));np.add.at(r,(local,w),v);r=np.cumsum(r,axis=0)
    active=np.ones((n,nw),bool);epoch=np.zeros((n,nw),int)
    rv=np.full((n,nw,3),np.nan);z=eq[eq.block==b.block]
    rv[z.frame.to_numpy(int)-int(b.start),z.walker.to_numpy(int)]=z[['Rveh_x','Rveh_y','Rveh_z']].to_numpy(float)
   else:
    r=h5['walkers/Rstr_A'][int(b.start):int(b.stop)].astype(float)
    active=h5['walkers/active_aqueous'][int(b.start):int(b.stop)].astype(bool)
    epoch=h5['walkers/epoch'][int(b.start):int(b.stop)].astype(int)
    rv=h5['walkers/Rveh_A'][int(b.start):int(b.stop)].astype(float)
   for tau in lags:
    lag=int(round(tau/dt));require(np.isclose(lag*dt,tau),'Lag not on saved grid')
    s=window_sums(r,q,active,epoch,lag,stride)
    if s is None:continue
    require(np.isclose(s['MSD_A2'],s['Q_self_A2']+s['mutual_A2'],atol=1e-8),'Matched closure failed')
    i=np.arange(0,n-lag,stride);j=i+lag;valid=active[i]&active[j]&(epoch[i]==epoch[j])
    ds=r[j]-r[i];dv=rv[j]-rv[i]
    require(np.isfinite(dv[valid]).all(),'Vehicular probes do not cover matched windows')
    veh=float(np.sum(dv*dv,axis=2)[valid].mean());cross=float((2*np.sum(ds*dv,axis=2))[valid].mean())
    total=float(np.sum((ds+dv)**2,axis=2)[valid].mean())
    require(np.isclose(total,s['MSD_A2']+veh+cross),'Total/structural/vehicular closure failed')
    rows.append(dict(condition=c['id'],environment=c['environment'],block=b.block,lag_ps=tau,
                     **s,MSD_veh_A2=veh,MSD_cross_A2=cross,MSD_total_A2=total,F_matched=s['MSD_A2']/s['Q_self_A2'] if s['Q_self_A2']>0 else np.nan))
 finally:
  if h5 is not None:h5.close()
 out.mkdir();table=pd.DataFrame(rows);table.to_csv(out/'matched_windows.csv',index=False)
 fits=[]
 windows=[(10,100),(100,500)] if c['environment']=='KOH' else [(10,100)]
 for bid,g in table.groupby('block'):
  for lo,hi in windows:
   z=g[g.lag_ps.between(lo,hi)];
   if len(z)<3:continue
   d=np.polyfit(z.lag_ps,z.MSD_A2,1)[0]/6;q=np.polyfit(z.lag_ps,z.Q_self_A2,1)[0]/6
   dveh=np.polyfit(z.lag_ps,z.MSD_veh_A2,1)[0]/6;dcross=np.polyfit(z.lag_ps,z.MSD_cross_A2,1)[0]/6
   fits.append(dict(condition=c['id'],environment=c['environment'],block=bid,fit_min_ps=lo,fit_max_ps=hi,
        D_str_A2_ps=d,D_veh_A2_ps=dveh,D_cross_A2_ps=dcross,D_total_A2_ps=d+dveh+dcross,D_self_matched_A2_ps=q,D_mutual_A2_ps=d-q,
        f_matched=d/q if q>0 else np.nan,origin_stride_frames=stride))
 pd.DataFrame(fits).to_csv(out/'matched_fits.csv',index=False)
 dump(out/'DONE.json',dict(status='MATCHED_WINDOWS_COMPLETE',n_curve_rows=len(rows),
   n_fits=len(fits),origin_stride_frames=stride,
   definition='Every MSD and Q self term uses exactly the same active same-epoch endpoint windows; block-local fits. Ratios of fitted slopes are separate from finite-time MSD/Q.'))
 print(f'Matched windows complete: {out}')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--origin-stride',type=int,default=20);p.add_argument('--lags',type=float,nargs='+')
 a=p.parse_args();run(a.input,a.out,a.lags,a.origin_stride)
