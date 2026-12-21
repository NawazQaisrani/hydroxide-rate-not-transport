"""Check the KOH transfer events (Zenodo records) against the Stage-1 transfer correlations."""
import pandas as pd,numpy as np,sys,json
from pathlib import Path
R=Path(__file__).resolve().parent
def verify():
    rows=[];K=R/'records/KOH'
    corr=pd.read_csv(R/'workflow/source_data/koh_stage1/stage1_jump_autocorrelation.csv')
    t=pd.read_csv(R/'workflow/source_data/koh_stage1/stage1_transport.csv')
    for s in t.itertuples():
        base=K/'complete_block_events'/s.system
        with np.load(base/'events.npz',allow_pickle=False) as a:
            frame=a['frame']; k=a['block']; w=a['walker']; j=a['jump_vec_A'].astype('float64')
        keep=(frame%200000!=0)
        assert np.array_equal(k,frame//200000) and len(set(k))==s.n_blocks
        pred=[]
        for i in sorted(set(k)):
            use=(k==i)&keep
            v=j[use];walk=w[use]; order=walk.argsort(kind='stable')
            seqs=np.split(v[order],np.flatnonzero(np.diff(walk[order]))+1)
            c0=np.einsum('ij,ij->',v,v)/len(v);block=[1.]
            for lag in range(1,31):
                num=sum(np.einsum('ij,ij->',a[:-lag],a[lag:]) for a in seqs)
                denom=sum(max(0,len(a)-lag) for a in seqs)
                block.append(num/denom/c0)
            pred.append(block)
        c=corr[corr.system==s.system].sort_values('k')
        delta=np.max(abs(np.mean(pred,axis=0)-c.Ck_over_C0_mean.to_numpy()))
        semdiff=np.max(abs(np.std(pred,axis=0,ddof=1)/np.sqrt(len(pred))-c.Ck_over_C0_sem.to_numpy()))
        row=dict(system=s.system,total_t21=len(k),boundary_events=int((~keep).sum()),retained=int(keep.sum()),stage1_count=s.n_transfers_total,max_error_Ck=delta,max_error_sem=semdiff)
        print(row,flush=True);rows.append(row)
    result=pd.DataFrame(rows)
    if (result.retained!=result.stage1_count).any() or result[['max_error_Ck','max_error_sem']].max().max()>1e-6:raise ValueError('Block check failed')
    return result
if __name__=='__main__':
    df=verify()
    if len(sys.argv)>1:df.to_csv(sys.argv[1],index=False)
