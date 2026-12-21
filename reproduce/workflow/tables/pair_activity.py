"""Pair activity (Gamma_pair, G0, N_raw, N_eff, f_intra, f_inter) from the KOH and AEM pair tables."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'source_data/pair_residences'
DEST=SRC/'derived';DEST.mkdir(exist_ok=True)
LAM=[50,20,15,12,10,5]
IDS=['1koh','2koh','4koh','10koh','18koh','25koh']

def run():
 c=pd.read_csv(ROOT/'plots/main/data/conditions.csv')
 k=c[(c.family=='KOH')&(c.temperature_K==333)].set_index('condition_id').loc[IDS]
 a=c[(c.family=='AEM')&(c.temperature_K==350)&c['lambda'].isin(LAM)].set_index('lambda').loc[LAM]
 f=pd.read_csv(SRC/'koh/pair_factorization/P2_factorization_summary.csv').set_index('system').loc[IDS]
 t=pd.read_csv(SRC/'aem/AEM_transport_blocks.csv');t=t[(t.temperature_K==350)&t['lambda'].isin(LAM)]
 p=pd.read_csv(SRC/'aem/AEM_pair_factorization_blocks.csv');p=p[(p.temperature_K==350)&p['lambda'].isin(LAM)]
 merged=t.merge(p,on=['condition_id','temperature_K','lambda','block'],validate='one_to_one')
 assert np.max(np.abs(merged.D_structural_A2_ps/merged.D0_pair_A2_ps-merged.eta_inter))<1e-12
 merged.to_csv(DEST/'AEM_matched_block_statistics.csv',index=False)
 pair=[]
 for fam,cond,ref in [('KOH',k,f),('AEM',a,None)]:
  for index,row in cond.iterrows():
   if fam=='KOH':g=f.loc[index];g0=g.G0_pair_A2_mean;g0e=g.G0_pair_A2_sem
   else:
    z=merged[merged['lambda']==index];g0=z.mean_pair_gstr2_A2.mean();g0e=z.mean_pair_gstr2_A2.sem()
   pair.append({'family':fam,'condition_id':index if fam=='KOH' else row.condition_id,
                'w':dict(zip(IDS,[98,48,23,8,64/18,2]))[index] if fam=='KOH' else index,
                'pair_rate_mean':row.pair_rate_mean,'pair_rate_sem':row.pair_rate_sem,
                'G0_mean':g0,'G0_sem':g0e,'D0_pair_mean':row.D0_pair_mean,
                'f_inter_mean':row.eta_inter_mean,'Dstr_mean':row.D_structural_mean})
 pair=pd.DataFrame(pair);pair.to_csv(DEST/'pair_activity.csv',index=False)
 # Ratios of means provide an exact secondary logarithmic identity. The
 # rate-weighted G0* absorbs the block rate/G0 covariance explicitly.
 windows=pd.read_csv(SRC/'koh/pair_rewards/M0_direct_transport_summary.csv')
 for cid,row in k.iterrows():
  z=windows[(windows.system==cid)&(windows.fit_window=='10:100')].iloc[0]
  assert abs(z.D_str_mean-row.D_structural_mean)<1e-12
 windows.to_csv(DEST/'KOH_completed_fit_windows.csv',index=False)
 logrows=[]
 for fam,rich,poor,win in [('KOH','1koh','25koh','10:100'),('KOH','1koh','25koh','100:500'),('AEM','T350K_lambda50','T350K_lambda5','10:100'),('AEM','T350K_lambda20','T350K_lambda5','10:100')]:
  x=pair.set_index('condition_id').loc[[rich,poor]]
  D=x.Dstr_mean.to_numpy()
  if fam=='KOH' and win!='10:100':D=windows[windows.fit_window==win].set_index('system').loc[[rich,poor]].D_str_mean.to_numpy()
  rate=x.pair_rate_mean.to_numpy();D0=x.D0_pair_mean.to_numpy();gstar=6*D0/rate;inter=D/D0
  vals={'pair_rate':rate,'G0_rate_weighted':gstar,'independent_pair_scale':D0,'inter_ratio_of_means':inter,'D_structural':D}
  denom=np.log(D[0]/D[1]);shares=[]
  for key,v in vals.items():
   ratio=v[0]/v[1];share=np.log(ratio)/denom
   logrows.append({'family':fam,'rich':rich,'poor':poor,'fit_window_ps':win,'quantity':key,'rich_value':v[0],'poor_value':v[1],'rich_over_poor':ratio,'log_ratio':np.log(ratio),'log_share':share})
   if key in ['pair_rate','G0_rate_weighted','inter_ratio_of_means']:shares.append(share)
  assert abs(sum(shares)-1)<1e-12
 pd.DataFrame(logrows).to_csv(DEST/'endpoint_log_decomposition.csv',index=False)
 # Available frame counts explain complete-block counts. Do not infer why
 # upstream frame records are shorter than nominal production durations.
 coverage=pd.read_csv(SRC/'koh/pair_rewards/M0_accounting_summary.csv')
 coverage['record_span_ns']=(coverage.n_frames-1)*5e-6
 coverage['frames_per_block']=200000
 assert (coverage.n_frames//200000==coverage.n_complete_blocks).all()
 coverage.to_csv(DEST/'KOH_analysed_record_coverage.csv',index=False)
 assert coverage.max_full_accounting_residual_A.max()<1e-10
 ledger=[]
 for lam in LAM:
  d=json.loads((SRC/'aem'/f'T350K_lambda{lam}__AEM_calculator_diagnostics.json').read_text())
  row={'lambda':lam,'initial_unresolved_deficits':d['initial_unresolved_membrane_defects'],
       'initial_reference_CH_bonds':d['initial_reference_C_H_bonds'],
       'aq_to_membrane':d['aq_to_membrane'],'membrane_to_aq':d['membrane_to_aq'],
       'ledger_failures':d['ledger_failures'],'mean_n_mem':a.loc[lam,'mean_n_mem']}
  assert row['initial_reference_CH_bonds']+row['initial_unresolved_deficits']==256
  assert row['ledger_failures']==0
  ledger.append(row)
 pd.DataFrame(ledger).to_csv(DEST/'AEM_deficit_initialization_and_exchange.csv',index=False)
 # Endpoint sensitivity keeps lambda50 in the series; no selective re-anchoring.
 endpoints=[]
 for rich in [50,20]:
  for key in ['D_total_mean','D_structural_mean','pair_rate_mean','eta_inter_mean','f_eff_mean','p_exact_return_mean']:
   endpoints.append({'reference_lambda':rich,'dry_lambda':5,'quantity':key,'rich_value':a.loc[rich,key],'dry_value':a.loc[5,key],'rich_over_dry':a.loc[rich,key]/a.loc[5,key]})
 pd.DataFrame(endpoints).to_csv(DEST/'AEM_reference_endpoint_sensitivity.csv',index=False)
 # Diagnostic one-step closure. This is a tested assumption, not a fitted
 # generator or a prediction from local geometry; classify its failure plainly.
 corr=pd.read_csv(ROOT/'plots/main/data/pair_correlations.csv')
 closure=[]
 for cid in ['1koh','25koh','T350K_lambda50','T350K_lambda5']:
  rho=corr[(corr.condition_id==cid)&(corr.k==1)]['mean'].iloc[0]
  obs=c.set_index('condition_id').loc[cid,'eta_inter_mean']
  closure.append({'condition_id':cid,'rho_G1_over_G0':rho,'assumed_geometric_sum':(1+rho)/(1-rho),'measured_f_inter_mean':obs})
 pd.DataFrame(closure).to_csv(DEST/'one_step_geometric_closure_diagnostic.csv',index=False)
 report={'primary_window_source_agreement':True,'log_identity_max_residual':'<1e-12',
         'max_KOH_saved_accounting_residual_A':float(coverage.max_full_accounting_residual_A.max()),
         'n_complete_KOH_blocks':coverage.set_index('system').n_complete_blocks.to_dict(),
         'AEM_zero_ledger_failures':True,'matched_survival_Q_computed':False,
         'source_hashes':{str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in SRC.rglob('*') if q.is_file() and 'derived' not in q.parts}}
 (ROOT/'logs/pair_activity_checks.json').write_text(json.dumps(report,indent=2))
 print('Pair-activity tables written; identities checked.')

if __name__=='__main__':run()
