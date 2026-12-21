#!/usr/bin/env python3
"""Block summaries and additive, finite-support displacement partitions.
These are associations/standardizations, not causal mediation percentages.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from mechanism.core import *

FEATURES=['A_n_acc_water','B_n_acc_water','A_n_don_water','B_n_don_water',
 'A_X_eligible','B_X_eligible','A_n_alternatives','B_n_alternatives',
 'A_n_cation_4p0','B_n_cation_4p0','n_forward_relays','n_two_step_relays',
 'A_three_accepted_with_donated','B_three_accepted_with_donated',
 'A_three_accepted_dangling','B_three_accepted_dangling',
 'A_four_accepted_with_donated','B_four_accepted_with_donated']

def read(folder,name):
 try:return pd.read_csv(folder/(name+'.csv.gz'))
 except pd.errors.EmptyDataError:return pd.DataFrame()

def sequences(pairs):
 valid=pairs[pairs.reward_valid==1]
 for _,g in valid.groupby(KEY+['block'],sort=False):
  g=g.sort_values('entry_frame').reset_index(drop=True)
  cut=np.r_[0,1+np.flatnonzero(g.next_pair_id.to_numpy()[:-1]!=g.pair_id.to_numpy()[1:]),len(g)]
  for lo,hi in zip(cut[:-1],cut[1:]):yield g.iloc[lo:hi]

def label(values):
 a=np.asarray(values,float)
 return np.where(~np.isfinite(a),'missing',np.where(a>=4,'4+',np.nan_to_num(a,nan=-1).astype(int).astype(str)))

def correlation_partition(pairs,geometry,kmax):
 """Origin-normalized G_k. Label contribution sums exactly to unconditioned G_k.
 Conditional-on-survival mean reported separately; finite K is not D_infinity.
 """
 selected=geometry[geometry.phase=='entry_post'].copy()
 require(selected.pair_id.is_unique,'Duplicate entry geometries')
 merged=pairs.merge(selected[['pair_id']+FEATURES],on='pair_id',how='left',validate='one_to_one')
 rows=[]
 for block,gblock in merged[merged.reward_valid==1].groupby('block'):
  N=len(gblock);sums={}
  for g in sequences(gblock):
   v=g[['g_x','g_y','g_z']].to_numpy(float)
   for k in range(min(kmax,len(g)-1)+1):
    dots=np.einsum('ij,ij->i',v[:len(v)-k],v[k:]);left=g.iloc[:len(g)-k]
    for feature in FEATURES:
     labs=label(left[feature])
     for state in np.unique(labs):
      z=dots[labs==state];key=(k,feature,state)
      n,s=sums.get(key,(0,0.));sums[key]=(n+len(z),s+float(z.sum()))
  for (k,feature,state),(n,s) in sums.items():
   rows.append(dict(block=block,k=k,feature=feature,state=state,valid_products=n,n_origins=N,
      dot_sum_A2=s,G_contribution_A2=s/N,G_conditional_A2=s/n))
 result=pd.DataFrame(rows)
 # Every feature independently partitions the same unconditioned sum at every k.
 check=result.groupby(['block','k','feature']).dot_sum_A2.sum().unstack('feature')
 require(np.allclose(check.to_numpy(),check.iloc[:,0].to_numpy()[:,None]),'Correlation partition closure failed')
 return result

def sample_connections(probes):
 """Discrete-cadence transitions; never claim exact HB lifetimes from these probes."""
 rows=[]
 for (block,pid),g in probes.groupby(['block','pair_id'],sort=False):
  g=g.sort_values('frame');t=g.frame.to_numpy(int)
  dt=g.age_ps.to_numpy(float)
  for name in ['A_X_eligible','B_X_eligible','A_n_alternatives','B_n_alternatives']:
   v=g[name].to_numpy(float);z=(v>0)
   rows.append(dict(block=block,pair_id=pid,feature=name,n_probes=len(v),fraction_present=float(z.mean()),
      n_sampled_gains=int(np.sum(~z[:-1]&z[1:])),n_sampled_losses=int(np.sum(z[:-1]&~z[1:])),
      first_observed_present_age_ps=float(dt[np.flatnonzero(z)[0]]) if z.any() else np.nan,
      first_probe_present=int(z[0]),last_probe_present=int(z[-1]),
      observed_probe_span_ps=float(dt[-1]-dt[0]) if len(dt)>1 else 0.,
      max_frame_gap=int(np.max(np.diff(t))) if len(t)>1 else 0))
  for side in ['A','B']:
   sets=[set(str(value).split(';'))-{'','nan'} for value in g[side+'_alternative_ids']]
   gained=sum(len(b-a) for a,b in zip(sets[:-1],sets[1:]));lost=sum(len(a-b) for a,b in zip(sets[:-1],sets[1:]))
   retained=sum(len(a&b) for a,b in zip(sets[:-1],sets[1:]))
   rows.append(dict(block=block,pair_id=pid,feature=side+'_alternative_identity',n_probes=len(g),
      observed_probe_span_ps=float(dt[-1]-dt[0]) if len(dt)>1 else 0.,
      n_sampled_identity_gains=gained,n_sampled_identity_losses=lost,n_sampled_identity_retentions=retained))
 return pd.DataFrame(rows)

def run(folder,out,kmax=30,bootstrap=1000):
 require(not out.exists(),'Analysis output exists')
 done=json.loads((folder/'DONE.json').read_text());c=json.loads((folder/'condition.json').read_text())
 p=read(folder,'pairs');e=read(folder,'events');geo=read(folder,'pair_geometry');eq=read(folder,'equilibrium');trans=read(folder,'transfer_geometry')
 probes=pd.read_csv(folder/'connection_time.csv.gz',usecols=['block','pair_id','frame','age_ps','A_X_eligible','B_X_eligible','A_n_alternatives','B_n_alternatives','A_alternative_ids','B_alternative_ids']);blocks=pd.read_csv(folder/'blocks.csv')
 require(not p.empty and not geo.empty,'No pair geometries')
 out.mkdir();stats=[]
 for b in blocks.itertuples():
  ep=e[e.block==b.block];pp=p[(p.block==b.block)&(p.reward_valid==1)]
  d0=float(np.sum(ep[VEC].to_numpy(float)**2)/(6*b.exposure_ps))
  d0pair=float(pp.g2.sum()/(6*b.exposure_ps));classified=pp[pp.fate!='unclassified']
  stats.append(dict(condition=c['id'],environment=c['environment'],block=b.block,exposure_ps=b.exposure_ps,
   n_raw=len(ep),n_pairs=len(pp),raw_rate=len(ep)/b.exposure_ps,pair_rate=len(pp)/b.exposure_ps,
   D0_raw=d0,D0_pair_boundary=d0pair,fintra_boundary=d0pair/d0 if d0>0 else np.nan,
   G0=pp.g2.mean(),G_internal2=pp.internal2.mean(),G_terminal2=pp.terminal2.mean(),
   G_internal_terminal2=pp.internal_terminal2.mean(),residence_ps=pp.residence_ps.mean(),
   P_exact=float(np.mean(classified.fate=='exact_return')) if len(classified) else np.nan))
 summary=pd.DataFrame(stats);summary.to_csv(out/'block_transport.csv',index=False)
 require(np.allclose(summary.G0,summary.G_internal2+summary.G_terminal2+summary.G_internal_terminal2,equal_nan=True),'Mean G0 decomposition failed')
 for phase in ['entry_post','pre_exit']:
  g=geo[geo.phase==phase].merge(p[['pair_id','fate','reward_valid','g2','residence_ps']],on='pair_id',validate='one_to_one')
  g=g[(g.block>=0)&(g.reward_valid==1)]
  rows=[]
  for feature in FEATURES:
   g['state']=label(g[feature])
   for (bid,state),z in g.groupby(['block','state']):
    rows.append(dict(block=bid,phase=phase,feature=feature,state=state,n_pairs=len(z),
       P_exact=np.mean(z.fate=='exact_return'),P_onward=np.mean(z.fate=='onward'),
       P_branch=np.mean(z.fate=='branch_back'),mean_g2=z.g2.mean(),mean_residence_ps=z.residence_ps.mean()))
  pd.DataFrame(rows).to_csv(out/f'conditioned_pathways_{phase}.csv',index=False)
 # Reference retains observed exit side. Report side occupancy separately.
 pre=geo[geo.phase=='pre_exit'].merge(p[['pair_id','A','B','X','exit_side_atom','fate','reward_valid']],on='pair_id')
 pre=pre[(pre.block>=0)&(pre.reward_valid==1)&(pre.X>=0)]
 pre['A_side']=pre.exit_side_atom==pre.A
 pre['n_selected_side_candidates']=np.where(pre.A_side,pre.A_n_candidates,pre.B_n_candidates)
 pre['P_exact_null']=np.where(pre.A_side & (pre.A_n_candidates>0),pre.A_X_eligible/np.maximum(pre.A_n_candidates,1),0.)
 pre['observed_exact']=(pre.fate=='exact_return').astype(float)
 null=[]
 for bid,z in pre.groupby('block'):
  matched=z[z.actual_exit_eligible==1];aside=matched[matched.A_side]
  null.append(dict(block=bid,n_exits=len(z),n_matched=len(matched),coverage=len(matched)/len(z),
   P_A_side=z.A_side.mean(),P_exact_full=z.observed_exact.mean(),
   P_exact_matched=matched.observed_exact.mean(),P_exact_null=matched.P_exact_null.mean(),
   P_exact_given_A_obs=aside.observed_exact.mean(),P_exact_given_A_null=aside.P_exact_null.mean(),
   A_candidate_count=aside.A_n_candidates.mean()))
 pd.DataFrame(null).to_csv(out/'availability_reference.csv',index=False)
 corr=correlation_partition(p,geo,kmax);corr.to_csv(out/'correlation_partitions.csv',index=False)
 # Adjacent-pair products attributed to right residence's exit pathway.
 adj=[]
 for g in sequences(p):
  if len(g)<2:continue
  v=g[['g_x','g_y','g_z']].to_numpy(float);dot=np.einsum('ij,ij->i',v[:-1],v[1:])
  for bid,fate,z in zip(g.block.iloc[1:],g.fate.iloc[1:],dot):adj.append(dict(block=bid,fate=fate,dot=float(z)))
 if adj:
  q=pd.DataFrame(adj);q.groupby(['block','fate']).dot.agg(['count','mean','sum']).reset_index().to_csv(out/'adjacent_pathways.csv',index=False)
 sample_connections(probes).to_csv(out/'sampled_connection_dynamics.csv',index=False)
 # Candidate associations; contact is a descriptor, not an assumed exclusion rule.
 cand=read(folder,'candidates')
 if len(cand):
  cand=cand.merge(p[['pair_id','Y']],on='pair_id',validate='many_to_one')
  cand['eventual_exit_target']=(cand.candidate_atom==cand.Y).astype(int)
  cand['cation_contact']=(cand.n_cation_4p0>0).astype(int)
  cand['competing_OH_HB']=(cand.donates_to_other_OH>0).astype(int)
  z=cand[cand.block>=0].groupby(['block','phase','is_previous','cation_contact','competing_OH_HB'])
  z.agg(n_candidates=('eligible','size'),eligible_fraction=('eligible','mean'),
        eventual_target_fraction=('eventual_exit_target','mean'),mean_distance_A=('distance_A','mean')).reset_index().to_csv(out/'candidate_competition.csv',index=False)
 # Age profiles are conditional on the residence still being present at that age.
 probes['age_bin']=pd.cut(probes.age_ps,[0,.02,.05,.1,.2,.5,1,2,5,np.inf],right=False).astype(str)
 probes.groupby(['block','age_bin']).agg(n_probes=('pair_id','size'),n_residences=('pair_id','nunique'),
    previous_A_eligible=('A_X_eligible','mean'),alternatives_A=('A_n_alternatives','mean'),
    alternatives_B=('B_n_alternatives','mean')).reset_index().to_csv(out/'residence_age_profiles.csv',index=False)
 # Ordered structural-vehicular products on exactly the same valid pair chains.
 cross=[]
 for g in sequences(p):
  s=g[['g_x','g_y','g_z']].to_numpy(float);v=g[['v_x','v_y','v_z']].to_numpy(float)
  for k in range(min(kmax,len(g)-1)+1):
   n=len(g)-k
   for channel,left,right in [('SS',s,s),('SV',s,v),('VS',v,s),('VV',v,v)]:
    cross.append(dict(block=int(g.block.iloc[0]),k=k,channel=channel,n_products=n,
      dot_sum=float(np.einsum('ij,ij->',left[:n],right[k:]))))
 if cross:
  pd.DataFrame(cross).groupby(['block','k','channel'])[['n_products','dot_sum']].sum().reset_index().to_csv(out/'ordered_covariance_sums.csv',index=False)
 # Joint accepted/donated-HB populations: distinguish undercoordination with a dangling OH.
 joint=[]
 for population,tab,ac,dc in [('equilibrium',eq,'n_acc_water','n_don_water'),('pretransfer',trans,'old_n_acc_water','old_n_don_water')]:
  if len(tab):
   temp=tab[tab.block>=0].groupby(['block',ac,dc]).size().reset_index(name='count')
   temp=temp.rename(columns={ac:'n_accepted',dc:'n_donated'});temp['population']=population
   temp['fraction']=temp['count']/temp.groupby('block')['count'].transform('sum');joint.append(temp)
 if joint:pd.concat(joint).to_csv(out/'joint_coordination.csv',index=False)
 # Equilibrium populations and event enrichment: each active walker probe has equal weight.
 populations=[]
 for bid in sorted(eq.block.unique()):
  z=eq[eq.block==bid];t=trans[trans.block==bid]
  for count in range(0,7):
   pop=float(np.mean(z.n_acc_water==count if count<6 else z.n_acc_water>=6));event=float(np.mean(t.old_n_acc_water==count if count<6 else t.old_n_acc_water>=6)) if len(t) else np.nan
   populations.append(dict(block=bid,n_accepted=str(count) if count<6 else '6+',equilibrium_population=pop,pretransfer_population=event,
      event_enrichment=event/pop if pop>0 else np.nan,n_equilibrium=len(z),n_transfers=len(t)))
 pd.DataFrame(populations).to_csv(out/'coordination_populations.csv',index=False)
 # Block bootstrap of block means, not an event-level independent-error estimate.
 rng=np.random.default_rng(1735);rows=[]
 for table,name in [(summary,'transport'),(pd.DataFrame(null),'availability')]:
  for metric in table.select_dtypes(include=[np.number]).columns:
   if metric=='block':continue
   x=table[metric].dropna().to_numpy();n=len(x)
   if not n:continue
   ci=(np.nan,np.nan)
   if n>=2:
    means=np.mean(x[rng.integers(0,n,size=(bootstrap,n))],axis=1);ci=np.quantile(means,[.025,.975])
   rows.append(dict(table=name,metric=metric,n_blocks=n,mean=float(x.mean()),
      sem=float(x.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan,ci025=ci[0],ci975=ci[1]))
 pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
 dump(out/'DONE.json',dict(status='PILOT_ANALYSIS' if done['pilot'] else 'ANALYSIS_COMPLETE',kmax=kmax,
  warning='Finite-support origin-normalized correlations are not an asymptotic diffusion estimate. Entry-conditioned results are prospective associations; pre-exit results are retrospective. Boundary-pair fintra has finite endpoint selection.',
  bootstrap=bootstrap,block_unit_ps=c['block_ps']))
 print(f'Analysis complete: {out}')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--kmax',type=int,default=30);p.add_argument('--bootstrap',type=int,default=1000)
 a=p.parse_args();require(a.kmax>=0 and a.bootstrap>=100,'Invalid analysis options');run(a.input,a.out,a.kmax,a.bootstrap)
