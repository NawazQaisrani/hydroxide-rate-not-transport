"""Check the AEM pair catalogues (Zenodo records) against the per-block pair tables."""
from pathlib import Path
import pandas as pd, numpy as np, json, hashlib, sys
R=Path(__file__).resolve().parent
def verify():
    records=[]
    data=R/'workflow/source_data/pair_residences/aem'
    ref=pd.read_csv(data/'AEM_pair_factorization_blocks.csv')
    for s in json.loads((R/'conditions.json').read_text())['conditions']:
        if s['environment']!='AEM':continue
        rel=Path(s['source_result_root']).relative_to('AEM/results')
        src=R/'records/AEM_pair_catalogues'/rel
        prov=data/f"{s['id'][4:]}__AEM_calculator_provenance.json"
        a=pd.read_csv(src/'AEM_pair_episodes.csv.gz',usecols=['episode_id','block','n_raw_hops','pair_fate'])
        b=pd.read_csv(src/'AEM_pair_rewards.csv.gz',usecols=['episode_id','block','n_raw_hops','pair_fate','g_str2_A2'])
        t=ref.loc[ref.condition_id==s['id'][4:]].sort_values('block').set_index('block')
        pp=b[b.block.isin(t.index)].groupby('block').g_str2_A2.agg(['size','mean'])
        n_diff=int(abs(pp['size']-t.n_pair_rewards).sum())
        err=float((pp['mean']-t.mean_pair_gstr2_A2).abs().max())
        matches=hashlib.sha256(prov.read_bytes()).hexdigest()==s['provenance_sha256']
        print(s['id'],len(a),len(b),len(t),int(t.n_pair_rewards.sum()),n_diff,err,matches,flush=True)
        assert matches and len(t)>0 and t.index.equals(pp.index) and n_diff==0 and err<1e-8
        assert b.episode_id.isin(a.episode_id).all()
        records.append(dict(condition=s['id'],total_episodes=len(a),total_rewards=len(b),reference_blocks=len(t),rewards_in_reference_blocks=int(t.n_pair_rewards.sum()),max_abs_error_G0_A2=err,provenance_sha256_match=matches))
    assert len(records)==6
    return pd.DataFrame(records)
if __name__=='__main__':
    df=verify()
    if len(sys.argv)>1:df.to_csv(sys.argv[1],index=False)
