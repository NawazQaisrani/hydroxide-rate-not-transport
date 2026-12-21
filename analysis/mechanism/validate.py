#!/usr/bin/env python3
"""Fail on accounting mismatch; benchmark differences are explicitly reported."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from mechanism.core import *


def validate(folder):
 d=json.loads((folder/'DONE.json').read_text());c=json.loads((folder/'condition.json').read_text())
 e=pd.read_csv(folder/'events.csv.gz');p=pd.read_csv(folder/'pairs.csv.gz');blocks=pd.read_csv(folder/'blocks.csv')
 require(len(e)==d['n_events'] and len(p)==d['n_pairs'],'Count mismatch')
 require(e.event_id.is_unique and p.pair_id.is_unique,'Duplicate IDs')
 require(np.isfinite(e[VEC].to_numpy()).all(),'Missing signed raw vectors')
 for _,g in e.groupby(KEY):
  g=g.sort_values('frame');require(np.array_equal(g.old.to_numpy()[1:],g.new.to_numpy()[:-1]),'Broken identity chain')
 good=p[p.reward_valid==1]
 require(np.allclose(good.g2,good.internal2+good.terminal2+good.internal_terminal2),'Pair reward decomposition failed')
 require(np.allclose(good.total2,good.g2+good.v2+good.cross2),'Pair structural-vehicular closure failed')
 require(not ((p.fate=='exact_return') & ((p.exit_side_atom!=p.A)|(p.Y!=p.X))).any(),'Invalid exact-return assignment')
 reference_checks=[]
 if not d['pilot']:
  if c['environment']=='KOH':
   diag=pd.read_csv(c['diagnostics']).iloc[0]
   require(len(e)==int(diag.n_events_catalogued),'Source KOH catalogue count changed')
   require(int((e.block>=0).sum())==int(diag.n_events_complete_blocks),'Source KOH complete-block event mismatch')
   reference_checks.append('KOH source raw counts match exactly; published transport lineage checked separately')
  else:
   tab=Path(c['cache']).parent/'AEM_transport_blocks.csv'
   require(tab.is_file(),'AEM source transport block table absent')
   original=pd.read_csv(tab)
   require(len(original)==len(blocks),'AEM source complete block mismatch')
   for b in blocks.itertuples():
    row=original[original.block==b.block];require(len(row)==1,'AEM source block IDs differ')
    row=row.iloc[0];z=e[e.block==b.block]
    require(len(z)==int(row.n_raw_hops),'AEM source raw event count differs')
    require(np.isclose(b.exposure_ps,row.exposure_ps,atol=1e-5),'AEM source exposure differs')
   reference_checks.append('AEM source event counts/exposure match exactly')
 report=dict(status='PILOT_ACCOUNTING_PASS' if d['pilot'] else 'ACCOUNTING_PASS',checks=reference_checks,
   n_events=len(e),n_complete_pairs=len(good),n_blocks=len(blocks),
   note='Accounting PASS is not molecular mechanism confirmation or an asymptotic correlation-convergence claim.')
 dump(folder/'VALIDATION.json',report);print(json.dumps(report,indent=2));return report

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);a=p.parse_args();validate(a.input)
