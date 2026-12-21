#!/usr/bin/env python3
"""Combine independently fitted diffusion with the raw and pair reference scales."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from mechanism.core import require,dump

def run(root):
 a=pd.read_csv(root/'analysis/block_transport.csv');m=pd.read_csv(root/'matched/matched_fits.csv')
 require(len(m)>0,'No diffusion fits; extend trajectories/lags')
 z=m.merge(a,on=['condition','environment','block'],validate='many_to_one')
 z['f_eff_exposure']=z.D_str_A2_ps/z.D0_raw
 z['f_inter_boundary']=z.D_str_A2_ps/z.D0_pair_boundary
 z['factorization_residual']=z.f_eff_exposure-z.fintra_boundary*z.f_inter_boundary
 require(np.max(np.abs(z.factorization_residual))<1e-10,'Factorization closure failed')
 z['reference_selection_ratio']=z.D_self_matched_A2_ps/z.D0_raw
 # f_eff_exposure = f_matched * (Dself_matched / D0_exposure).
 require(np.allclose(z.f_eff_exposure,z.f_matched*z.reference_selection_ratio),'Matched/exposure ratio closure failed')
 z.to_csv(root/'transport_factors.csv',index=False)
 dump(root/'TRANSPORT_COMPLETE.json',dict(status='COMPLETE',n_rows=len(z),
  note='f_matched uses matched-window self slopes. f_eff_exposure retains the original all-active exposure reference. Their difference is reported explicitly; finite boundary sampling remains labelled.'))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);a=p.parse_args();run(a.input)
