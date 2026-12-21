#!/usr/bin/env python3
"""Resolve known cluster sources into an explicit, reviewable run manifest."""
import argparse,json
from pathlib import Path
from mechanism.core import dump,require,sha,AEM_SHA

HERE=Path(__file__).resolve().parent
SYSTEMS={'1koh':(.56,1,14.4054,297),'2koh':(1.13,2,14.3382,294),
'4koh':(2.32,4,14.2067,288),'10koh':(6.26,10,13.8452,270),
'18koh':(12.25,18,13.4644,246),'25koh':(17.89,25,13.2359,225)}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--koh-root',type=Path,required=True,help='KOH project folder (holds results/tables/stage3_transfer_gate and the trajectories)')
 p.add_argument('--aem-root',type=Path,required=True,help='AEM project folder')
 p.add_argument('--stage3-dir',type=Path,help='Exact directory containing <system>/stage3_events.csv.gz; otherwise require one unambiguous catalogue per system')
 p.add_argument('--systems',nargs='+',default=['1koh','2koh','4koh','10koh','18koh','25koh','lambda50','lambda20','lambda15','lambda12','lambda10','lambda5'])
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();require(not a.output.exists(),'Manifest exists; choose a new name')
 conditions=[]
 for sys in a.systems:
  if sys in SYSTEMS:
   c,n,box,atoms=SYSTEMS[sys]
   root=a.stage3_dir or a.koh_root/'results/tables/stage3_transfer_gate'
   choices=[root/sys/'stage3_events.csv.gz'] if a.stage3_dir else sorted(root.glob('*/'+sys+'/stage3_events.csv.gz'))
   choices=[x for x in choices if x.is_file()]
   require(len(choices)==1,f'{sys}: expected one Stage3 event catalogue, found {len(choices)}. Supply --stage3-dir; no variant is chosen silently.')
   events=choices[0];diag=events.parent/'stage3_diagnostics.csv';prov=events.parent/'provenance.json'
   require(diag.is_file() and prov.is_file(),f'{sys}: Stage3 diagnostics/provenance missing')
   source_prov=json.loads(prov.read_text())
   require(source_prov.get('canonical') is True,'KOH source parameters are noncanonical; use a separately reviewed manifest')
   require(source_prov.get('walker_convention')=='continuous over full trajectory','KOH walker convention differs')
   trajectory=a.koh_root/sys/'md_trajectory.xyz';require(trajectory.is_file(),f'Missing {trajectory}')
   conditions.append(dict(id=sys,environment='KOH',c_M=c,temperature_K=333,n_defects=n,box_A=[box]*3,
       atoms=atoms,trajectory=str(trajectory),events=str(events),diagnostics=str(diag),provenance=str(prov),
       source_result_root=str(events.parent),events_sha256=sha(events),dt_ps=.005,block_ps=1000.,polymer_atoms=0,
       identity_source='locked Stage3 continuous walker ledger; publication benchmark check required'))
  else:
   require(sys.startswith('lambda'),'Unknown system '+sys);lam=int(sys[6:])
   run='full_21ns_v04' if lam==10 else 'production_v041'
   source=a.aem_root/f'results/T350K/lambda{lam}'/run
   prov=source/'AEM_calculator_provenance.json';report=source/'AEM_validation_report.json'
   require(prov.is_file() and report.is_file(),f'Missing AEM accepted source {source}')
   d=json.loads(prov.read_text());v=json.loads(report.read_text());cfg=d['config']
   require(d['calculator_sha256']==AEM_SHA and d['version']=='0.4.0','AEM source calculator differs')
   require(v.get('passed') is True and all(x['passed'] for x in v['checks']),'AEM source validation failed')
   conditions.append(dict(id=f'AEM_T350K_lambda{lam}',environment='AEM',lambda_nominal=lam,temperature_K=350,
       n_defects=cfg['nominal_defects'],atoms=cfg['expected_atoms'],trajectory=d['trajectory'],
       events=str(source/'AEM_raw_events.csv.gz'),cache=str(source/'AEM_calculator_cache.h5'),
       pbc=d['pbc'],provenance=str(prov),source_report=str(report),events_sha256=sha(source/'AEM_raw_events.csv.gz'),
       dt_ps=cfg['saved_dt_fs']/1000,block_ps=cfg['block_ps'],polymer_atoms=cfg['polymer_atoms'],
       source_result_root=str(source),identity_source='validated v0.4.0 cache and raw event ledger'))
 for c in conditions:
  for field in ['trajectory','events','provenance']+(['cache','pbc','source_report'] if c['environment']=='AEM' else ['diagnostics']):
   f=Path(c[field]);require(f.is_file(),f'Missing input {f}')
   c[field+'_size']=f.stat().st_size
   c[field+'_mtime_ns']=f.stat().st_mtime_ns
  c['provenance_sha256']=sha(c['provenance'])
  if c['environment']=='AEM':
   prov=json.loads(Path(c['provenance']).read_text())
   require(c['trajectory_size']==prov['trajectory_size'],'AEM trajectory size differs from accepted provenance')
  else:c['diagnostics_sha256']=sha(c['diagnostics'])
 dump(a.output,dict(schema='hydroxide-mechanism/1.0',conditions=conditions))
 print(f'Manifest: {a.output}; {len(conditions)} conditions. No calculations submitted.')
if __name__=='__main__':main()
