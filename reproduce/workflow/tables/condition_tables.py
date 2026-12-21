#!/usr/bin/env python3
"""Summarize the per-block mechanism results into condition means, fit windows and block bootstrap intervals."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ENDPOINTS=['1koh','25koh','AEM_T350K_lambda50','AEM_T350K_lambda5']
EXPECTED=['1koh','2koh','4koh','10koh','18koh','25koh']+[f'AEM_T350K_lambda{x}' for x in [50,20,15,12,10,5]]

def require(ok,msg):
 if not ok:raise ValueError(msg)

def metric(rows,condition,name,values,ensemble,definition):
 x=pd.Series(values,dtype=float).dropna()
 rows.append(dict(condition=condition,metric=name,ensemble=ensemble,definition=definition,
   n_blocks=len(x),mean=x.mean(),sem=x.sem() if len(x)>1 else np.nan))

def main(root,out):
 require(not out.exists(),'Choose a new output folder')
 out.mkdir(parents=True);(out/'data').mkdir();(out/'figures').mkdir()
 rows=[];availability={};vectors=[];audits=[];source_hashes=[]
 for condition in EXPECTED:
  folder=root/condition
  if not (folder/'TRANSPORT_COMPLETE.json').exists():
   audits.append(dict(condition=condition,status='INCOMPLETE_IN_ARCHIVE'));continue
  validation=json.loads((folder/'geometry/VALIDATION.json').read_text())
  require(validation['status']=='ACCOUNTING_PASS',f'{condition}: accounting validation not passed')
  for path in sorted(folder.rglob('*')):
   if path.is_file():source_hashes.append(dict(condition=condition,file=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  p=folder/'analysis';bt=pd.read_csv(p/'block_transport.csv').set_index('block')
  t=pd.read_csv(folder/'transport_factors.csv');primary=t[(t.fit_min_ps==10)&(t.fit_max_ps==100)]
  require(primary.block.is_unique,'Duplicate primary block estimates')
  require(abs(t.factorization_residual).max()<1e-10,'Factorization closure failed')
  require(np.allclose(bt.G0,bt.G_internal2+bt.G_terminal2+bt.G_internal_terminal2),'G0 closure failed')
  for name in ['D_str_A2_ps','D_total_A2_ps','raw_rate','pair_rate','f_matched','f_eff_exposure','reference_selection_ratio','fintra_boundary','f_inter_boundary']:
   metric(rows,condition,name,primary[name],'complete-block 10–100 ps fits','Block mean; membrane windows require persistent aqueous activity')
  for name in ['G0','G_internal2','G_terminal2','G_internal_terminal2','residence_ps']:
   metric(rows,condition,name,bt[name],'complete same-block pair residences','Entry excluded; terminal exit included')
  j=pd.read_csv(p/'joint_coordination.csv')
  for pop in ['equilibrium','pretransfer']:
   z=j[j.population==pop];ids=sorted(z.block.unique())
   v=(z.n_accepted*z.fraction).groupby(z.block).sum().reindex(ids)
   metric(rows,condition,pop+'_mean_accepted_water_HB',v,pop,'Accepted hydrogen bonds from neutral aqueous water only')
   for label,mask in [('four_accepted',(z.n_accepted==4)),('three_accepted_water_donation',(z.n_accepted==3)&(z.n_donated>0)),('three_accepted_no_water_donation',(z.n_accepted==3)&(z.n_donated==0))]:
    v=z.fraction.where(mask,0).groupby(z.block).sum().reindex(ids,fill_value=0)
    metric(rows,condition,pop+'_'+label,v,pop,'Water-specific count; no-water-donation does not establish a truly dangling OH')
  entry=pd.read_csv(p/'conditioned_pathways_entry_post.csv')
  for feat,state,label in [('A_n_alternatives','0','no_alternative_A'),('A_X_eligible','1','previous_X_eligible'),('B_three_accepted_with_donated','1','B_three_water_accept_and_donate'),('n_forward_relays','0','no_forward_relay')]:
   allrows=entry[entry.feature==feat];den=allrows.groupby('block').n_pairs.sum()
   chosen=allrows[allrows.state.astype(str)==state].set_index('block')
   fraction=chosen.n_pairs.reindex(den.index,fill_value=0)/den
   metric(rows,condition,'entry_fraction_'+label,fraction,'post-entry pair geometry','Denominator includes all valid complete pair residences; absent state rows count as zero')
   if len(chosen):
    for outcome in ['P_exact','P_onward','mean_residence_ps']:
     metric(rows,condition,label+'_'+outcome,chosen[outcome],'post-entry pair geometry','State-conditioned block means; accepted/donated bonds refer to water')
  av=pd.read_csv(p/'availability_reference.csv');availability[condition]=av
  require(av.coverage.min()>.98,'Inspect low availability-reference coverage')
  for name in ['P_A_side','P_exact_matched','P_exact_null','P_exact_given_A_obs','P_exact_given_A_null','coverage','A_candidate_count']:
   metric(rows,condition,name,av[name],'covered observed exits' if name not in ['P_A_side','coverage'] else 'all classified exits','Uniform donor selection retains observed exit side')
  metric(rows,condition,'observed_minus_reference',av.P_exact_matched-av.P_exact_null,'covered observed exits','Paired observed-minus-reference difference within each block')
  metric(rows,condition,'observed_over_reference',av.P_exact_matched/av.P_exact_null,'covered observed exits','Mean of block ratios, not ratio of condition means')
  corr=pd.read_csv(p/'correlation_partitions.csv')
  partition=corr.groupby(['block','k','feature']).G_contribution_A2.sum().unstack('feature')
  residual=np.max(np.abs(partition.to_numpy()-partition.iloc[:,0].to_numpy()[:,None]))
  require(residual<1e-9,'Geometry-conditioned correlation partition does not close')
  s=corr[(corr.feature=='B_three_accepted_with_donated')&(corr.state.astype(str)=='1')]
  zero=s[s.k==0].set_index('block');one=s[s.k==1].set_index('block');common=zero.index.intersection(one.index)
  ratio=one.loc[common,'G_contribution_A2']/zero.loc[common,'G_contribution_A2']
  metric(rows,condition,'B_three_water_accept_and_donate_adjacent_ratio',ratio,'post-entry three accepted water HBs and water donation',
    'Sum valid adjacent dot products / sum all class-origin squared pair displacements; finite support, not a cosine or long-time correlation factor')
  adj=pd.read_csv(p/'adjacent_pathways.csv');ng=adj.groupby('block')['count'].sum()
  for fate,g in adj.groupby('fate'):
   metric(rows,condition,'adjacent_'+fate+'_mean_dot_A2',g['mean'],'adjacent pair products','Pathway label belongs to the right residence; conditional dot product')
   w=g.set_index('block')['sum']/ng
   metric(rows,condition,'adjacent_'+fate+'_weighted_dot_A2',w,'adjacent pair products','Weighted dot product; pathway contributions sum to the adjacent average')
  for key,g in t.groupby(['fit_min_ps','fit_max_ps']):
   vectors.append(dict(condition=condition,fit_min_ps=key[0],fit_max_ps=key[1],n_blocks=len(g),
     D_str_mean=g.D_str_A2_ps.mean(),D_str_sem=g.D_str_A2_ps.sem(),D_total_mean=g.D_total_A2_ps.mean(),D_total_sem=g.D_total_A2_ps.sem(),
     f_matched_mean=g.f_matched.mean(),f_matched_sem=g.f_matched.sem()))
  audits.append(dict(condition=condition,status='PASS',n_blocks=len(bt),correlation_partition_max_residual=residual,
    factorization_max_residual=float(abs(t.factorization_residual).max()),minimum_reference_coverage=float(av.coverage.min())))
 result=pd.DataFrame(rows);result.to_csv(out/'data/condition_measures.csv',index=False)
 pd.DataFrame(vectors).to_csv(out/'data/fit_windows.csv',index=False)
 pd.DataFrame(audits).to_csv(out/'data/block_checks.csv',index=False)
 pd.DataFrame(source_hashes).to_csv(out/'data/source_file_hashes.csv',index=False)
 # Resample blocks within a condition, preserving observed/null pairing.
 rng=np.random.default_rng(20261028);comparisons=[]
 for env,rich,poor in [('KOH','1koh','25koh'),('AEM','AEM_T350K_lambda50','AEM_T350K_lambda5')]:
  a=availability[rich];b=availability[poor]
  ai=rng.integers(0,len(a),size=(20000,len(a)));bi=rng.integers(0,len(b),size=(20000,len(b)))
  for label,va,vb in [('observed_return',a.P_exact_matched,b.P_exact_matched),('reference_return',a.P_exact_null,b.P_exact_null),
    ('excess_return',a.P_exact_matched-a.P_exact_null,b.P_exact_matched-b.P_exact_null)]:
   draws=vb.to_numpy()[bi].mean(axis=1)-va.to_numpy()[ai].mean(axis=1);ci=np.quantile(draws,[.025,.975])
   comparisons.append(dict(environment=env,metric=label,rich_mean=va.mean(),poor_mean=vb.mean(),difference=vb.mean()-va.mean(),
      ci025=ci[0],ci975=ci[1],definition='Independent block bootstrap across conditions; observed and reference values paired within each block'))
 pd.DataFrame(comparisons).to_csv(out/'data/endpoint_bootstrap.csv',index=False)
 plot(result,out)
 missing=[x['condition'] for x in audits if x['status']!='PASS']
 (out/'summary.json').write_text(json.dumps(dict(status='COMPLETE_12_OF_12' if not missing else 'PARTIAL',missing=missing,
   completed=sum(x['status']=='PASS' for x in audits),source='archived per-block results; no new trajectory processing',
   definitions='Water-only coordination throughout; no-water-donation is not equivalent to no donation to all acceptors',
   unresolved_scope='Continuous HB lifetimes and full orientation/total-HB analysis are not supplied by this archive'),indent=2)+'\n')

def plot(t,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.ticker import PercentFormatter
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.65,'lines.linewidth':1.1})
 fig,axes=plt.subplots(2,2,figsize=(170/25.4,158/25.4))
 fig.subplots_adjust(left=.095,right=.98,top=.95,bottom=.12,hspace=.65,wspace=.40)
 x=np.array([0,1,2.7,3.7]);colors=['#0072B2','#0072B2','#D55E00','#D55E00'];hatches=['','///','','///']
 metrics=['equilibrium_mean_accepted_water_HB','entry_fraction_no_alternative_A',
 'B_three_water_accept_and_donate_P_exact','B_three_water_accept_and_donate_adjacent_ratio']
 labels=['Accepted HBs from water','No alternative donor at A',
 'Exact-return probability','Adjacent signed correlation ratio']
 for idx,(ax,name,label) in enumerate(zip(axes.flat,metrics,labels)):
  sub=t[t.metric==name].set_index('condition').loc[ENDPOINTS]
  ax.bar(x,sub['mean'],width=.72,color=colors,alpha=.85,edgecolor='white',linewidth=.6)
  for patch,hatch in zip(ax.patches,hatches):patch.set_hatch(hatch)
  ax.errorbar(x,sub['mean'],yerr=sub['sem'],fmt='none',ecolor='#222222',capsize=2,elinewidth=.8)
  ax.set_xticks(x,['Rich','Poor','Rich','Poor']);ax.set_ylabel(label)
  ax.set_box_aspect(1/1.4)
  if idx in [2,3]:ax.set_title('3 accepted water HBs + water donation',fontsize=7,pad=7)
  ax.spines[['top','right']].set_visible(False)
  ax.text(-.18,1.06,chr(97+idx),transform=ax.transAxes,fontweight='bold',fontsize=10)
  ax.text(.17,-.24,'KOH',transform=ax.transAxes,ha='center',color='#0072B2')
  ax.text(.83,-.24,'AEM',transform=ax.transAxes,ha='center',color='#D55E00')
  if idx in [1,2]:ax.yaxis.set_major_formatter(PercentFormatter(1))
  if idx==0:ax.set_ylim(0,4.7)
  if idx==1:ax.set_ylim(0,.50)
  if idx==2:ax.set_ylim(0,.68)
  if idx==3:ax.set_ylim(-.95,0);ax.axhline(0,color='#333333',lw=.6)
 for suffix in ['pdf','svg','png']:
  fig.savefig(out/'figures'/('Mechanism_evidence.'+suffix),dpi=300)
 plt.close(fig)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();main(a.input,a.output)
