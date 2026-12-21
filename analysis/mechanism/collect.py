#!/usr/bin/env python3
"""Collect condition/block results, compare paper benchmarks, and plot summaries."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from mechanism.core import dump,require
ROOT=Path(__file__).resolve().parent

def summarise(t,group,metrics):
 rows=[]
 for key,g in t.groupby(group,dropna=False):
  if not isinstance(key,tuple):key=(key,)
  row=dict(zip(group,key))
  for name in metrics:
   x=g[name].dropna();row[name+'_mean']=x.mean();row[name+'_sem']=x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
  row['n_blocks']=g.block.nunique();rows.append(row)
 return pd.DataFrame(rows)

def collect(manifest,base,out,allow_partial=False):
 require(not out.exists(),'Collection output exists')
 items=json.loads(manifest.read_text())['conditions'];parts=[];refs=[];availability=[]
 baseline=pd.read_csv(ROOT/'config/paper_baseline_reference.csv')
 missing=[]
 for c in items:
  folder=base/c['id']
  if not (folder/'TRANSPORT_COMPLETE.json').is_file():missing.append(c['id']);continue
  z=pd.read_csv(folder/'transport_factors.csv')
  for name in ['c_M','lambda_nominal','temperature_K']:z[name]=c.get(name,np.nan)
  # Common composition: water per K for KOH; nominal aqueous O per cation for AEM.
  # Keep the definitions explicit; do not silently identify water and aqueous oxygen counts.
  z['composition_axis']=float(c.get('lambda_nominal',(100-2*c['n_defects'])/c['n_defects']))
  parts.append(z)
  a=pd.read_csv(folder/'analysis/availability_reference.csv');a['condition']=c['id'];a['environment']=c['environment'];a['composition_axis']=z.composition_axis.iloc[0];availability.append(a)
  ident=c['id'].removeprefix('AEM_');ref=baseline[baseline.condition_id==ident]
  if len(ref):
   r=ref.iloc[0]
   for name,source_col in [('raw_rate','raw_rate_mean'),('P_exact','p_exact_return_mean'),('D_str_A2_ps','D_structural_mean')]:
    primary=z[(z.fit_min_ps==10)&(z.fit_max_ps==100)]
    value=float(primary[name].mean());target=float(r[source_col]);delta=value-target
    # Raw activity should agree to rounding; diffusion has a fresh origin grid.
    status=('PASS' if abs(delta)<=max(5e-5,abs(target)*1e-5) else 'REVIEW_SOURCE_LINEAGE') if name=='raw_rate' else 'COMPARE_SAMPLING'
    refs.append(dict(condition=c['id'],metric=name,new=value,paper_reference=target,difference=delta,status=status))
 require(allow_partial or not missing,'Missing full conditions: '+','.join(missing)+'; use --allow-partial only for an explicitly partial comparison')
 require(parts,'No full completed conditions')
 out.mkdir();t=pd.concat(parts);t.to_csv(out/'all_block_results.csv',index=False)
 group=['condition','environment','composition_axis','fit_min_ps','fit_max_ps']
 metrics=['raw_rate','pair_rate','D_str_A2_ps','D_veh_A2_ps','D_cross_A2_ps','D_total_A2_ps',
  'f_eff_exposure','f_matched','reference_selection_ratio','fintra_boundary','f_inter_boundary','P_exact','G0']
 s=summarise(t,group,metrics);s.to_csv(out/'condition_summary.csv',index=False)
 reblock=[]
 for key,g in t.groupby(['condition','fit_min_ps','fit_max_ps']):
  g=g.sort_values('block')
  for factor in [1,2,4,5]:
   n=(len(g)//factor)*factor
   if n<factor:continue
   # Require contiguous block IDs and the same segment before combining uncertainties.
   c=next(v for v in items if v['id']==key[0])
   ledger=pd.read_csv(base/c['id']/'geometry/blocks.csv').set_index('block')
   gg=g.iloc[:n]
   for metric in metrics:
    means=[]
    for start in range(0,n,factor):
     sub=gg.iloc[start:start+factor];bids=sub.block.to_numpy(int)
     if np.any(np.diff(bids)!=1) or ledger.loc[bids,'segment'].nunique()!=1:continue
     means.append(sub[metric].mean())
    x=np.asarray(means,float);x=x[np.isfinite(x)]
    if not len(x):continue
    reblock.append(dict(condition=key[0],fit_min_ps=key[1],fit_max_ps=key[2],metric=metric,
     block_factor=factor,n_groups=len(x),mean=float(x.mean()),
     sem=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else np.nan))
 pd.DataFrame(reblock).to_csv(out/'uncertainty_reblocking.csv',index=False)
 ref=pd.DataFrame(refs);ref.to_csv(out/'paper_benchmark_comparison.csv',index=False)
 a=pd.concat(availability);aa=summarise(a,['condition','environment','composition_axis'],
  ['P_A_side','P_exact_full','P_exact_matched','P_exact_null','coverage','A_candidate_count','P_exact_given_A_obs','P_exact_given_A_null'])
 aa.to_csv(out/'availability_summary.csv',index=False)
 # Endpoint log partition is an algebraic attribution, not a causal percentage.
 logs=[]
 for env,g in s[(s.fit_min_ps==10)&(s.fit_max_ps==100)].groupby('environment'):
  g=g.sort_values('composition_axis');poor=g.iloc[0];rich=g.iloc[-1]
  if len(g)<2:continue
  terms={k:np.log(rich[k+'_mean']/poor[k+'_mean']) for k in ['D_str_A2_ps','raw_rate','f_eff_exposure']}
  # Means of ratios do not multiply exactly; reconstruct using ratios of mean reference scales.
  zz=t[(t.environment==env)&(t.fit_min_ps==10)&(t.fit_max_ps==100)]
  rp=zz[zz.condition==rich.condition];pp=zz[zz.condition==poor.condition]
  D_r,D_p=rp.D_str_A2_ps.mean(),pp.D_str_A2_ps.mean();d0r,d0p=rp.D0_raw.mean(),pp.D0_raw.mean()
  gp_r,gp_p=rp.D0_pair_boundary.mean(),pp.D0_pair_boundary.mean()
  total=np.log(D_r/D_p);activity=np.log(d0r/d0p);intra=np.log((gp_r/d0r)/(gp_p/d0p));inter=np.log((D_r/gp_r)/(D_p/gp_p))
  require(np.isclose(total,activity+intra+inter),'Endpoint log closure failed')
  logs.append(dict(environment=env,water_rich=rich.condition,water_poor=poor.condition,
    log_structural_loss=total,log_raw_reference=activity,log_intra=intra,log_inter=inter,
    note='Central ratio-of-means algebra; no causal attribution. AEM exposure-reference selection is reported separately.'))
 pd.DataFrame(logs).to_csv(out/'endpoint_log_partition.csv',index=False)
 plot(s,aa,out)
 dump(out/'COLLECTION.json',dict(status='PARTIAL' if missing else 'COMPLETE',missing=missing,
  source_lineage_review=ref[ref.status=='REVIEW_SOURCE_LINEAGE'].to_dict('records') if len(ref) else [],
  note='Mechanistic conclusions require reviewing the conditioned displacement partitions, geometry populations, reference coverage and sampling controls together.'))
 print(f'Collection complete: {out}')

def plot(s,a,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
  'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7,'lines.linewidth':1.2})
 fig,axs=plt.subplots(2,2,figsize=(6.69,5.8),layout='constrained')
 colors={'KOH':'#0072B2','AEM':'#D55E00'}
 primary=s[(s.fit_min_ps==10)&(s.fit_max_ps==100)]
 for env,g in primary.groupby('environment'):
  g=g.sort_values('composition_axis');x=g.composition_axis
  for ax,metric in [(axs[0,0],'raw_rate'),(axs[0,1],'f_matched'),(axs[1,0],'D_str_A2_ps')]:
   ax.errorbar(x,g[metric+'_mean'],yerr=g[metric+'_sem'],marker='o',capsize=2,label=env,color=colors[env])
 for env,g in a.groupby('environment'):
  g=g.sort_values('composition_axis')
  axs[1,1].errorbar(g.composition_axis,g.P_exact_matched_mean,yerr=g.P_exact_matched_sem,marker='o',capsize=2,color=colors[env],label=env+' observed')
  axs[1,1].plot(g.composition_axis,g.P_exact_null_mean,'--',color=colors[env],label=env+' availability reference')
 labels=['Exchange frequency (ps$^{-1}$)','$f_{\\mathrm{matched}}$','Structural diffusion ($\\AA^2$ ps$^{-1}$)','Exact-return probability']
 for i,(ax,lab) in enumerate(zip(axs.flat,labels)):
  ax.set_xscale('log');ax.set_ylabel(lab);ax.set_xlabel('Composition (see caption definitions)');ax.set_box_aspect(1/1.4)
  ax.text(-.15,1.04,chr(97+i),transform=ax.transAxes,fontweight='bold')
  ax.spines[['top','right']].set_visible(False)
  ax.legend(loc='upper center',bbox_to_anchor=(.5,-.35),frameon=False,ncol=1)
 fig.savefig(out/'mechanism_overview.pdf',bbox_inches='tight');fig.savefig(out/'mechanism_overview.png',dpi=300,bbox_inches='tight');plt.close(fig)
 (out/'figure_caption.txt').write_text('Error bars: SEM across complete 1 ns blocks. Composition is H2O/K for KOH and nominal aqueous oxygen sites/fixed cation for AEM; these counts differ by the hydroxide contribution. f_matched is the ratio of fitted structural-MSD and matched self-term slopes over 10–100 ps. The availability reference retains the observed exit side and uses only exits whose actual target meets the HB/water criterion. It is a conditional reference, not a randomized molecular dynamics intervention.\n')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true')
 a=p.parse_args();collect(a.manifest,a.results,a.out,a.allow_partial)
