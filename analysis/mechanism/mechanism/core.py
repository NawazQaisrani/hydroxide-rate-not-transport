from __future__ import annotations
import gzip, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

AEM_SHA='825ceb70c542490859df63dc5118c9b16db46aedc89b0ce0526e2c026022ff2a'
KEY=['segment','walker','epoch']
VEC=['dx','dy','dz']
FATES=['onward','branch_back','exact_return','unclassified']

def require(ok, msg):
    if not ok: raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def mic(v,box): return v-box*np.rint(v/box)

def selected_xyz(path,natoms,required):
    """One sequential pass; only requested frames are converted to coordinates."""
    required=np.asarray(sorted(set(map(int,required))),np.int64)
    require(len(required)>0 and required[0]>=0,'Invalid requested XYZ frames')
    target=0
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt') as f:
        for sf in range(int(required[-1])+1):
            line=f.readline()
            require(line.strip(),f'XYZ EOF before source frame {sf}')
            require(int(line)==natoms,f'Atom count changed at source frame {sf}')
            comment=f.readline()
            require(bool(comment),'Missing XYZ comment')
            if sf==required[target]:
                rows=[f.readline().split() for _ in range(natoms)]
                require(all(len(r)>=4 for r in rows),f'Truncated XYZ at {sf}')
                symbols=np.asarray([r[0] for r in rows],dtype='U2')
                xyz=np.asarray([r[1:4] for r in rows],float)
                require(np.isfinite(xyz).all(),'Nonfinite XYZ')
                yield sf,symbols,xyz,comment
                target+=1
                if target==len(required): return
            else:
                for _ in range(natoms):
                    require(bool(f.readline()),f'Truncated skipped frame {sf}')


def chemistry(xyz,symbols,box,polymer_atoms=0,reference_c=None):
    """Nearest O vs fixed reference C, exactly as AEM v0.4.0/P32.
    KOH uses nearest-O parent counts. Carrier identities come from source ledgers.
    """
    o=np.flatnonzero(symbols=='O'); h=np.flatnonzero(symbols=='H')
    tree=cKDTree(np.mod(xyz[o],box),boxsize=box)
    dist,local=tree.query(np.mod(xyz[h],box))
    parent=o[local].copy(); kind=np.ones(len(h),np.int8)
    if reference_c is not None:
        reference_c=np.asarray(reference_c,int)
        require(len(reference_c)==len(h),'Reference-C/H topology mismatch')
        valid=reference_c>=0
        d=np.full(len(h),np.inf)
        d[valid]=np.linalg.norm(mic(xyz[h[valid]]-xyz[reference_c[valid]],box),axis=1)
        use=d<dist;parent[use]=reference_c[use];kind[use]=2
    counts=np.bincount(parent[kind==1],minlength=len(symbols))
    aq=o[o>=polymer_atoms];water=aq[counts[aq]==2];oh=aq[counts[aq]==1]
    return dict(o=o,h=h,parent=parent,kind=kind,counts=counts,aq=aq,water=water,oh=oh,
                poly_o=o[o<polymer_atoms],cat=np.flatnonzero(symbols==('N' if polymer_atoms else 'K')),
                poly_heavy=np.flatnonzero((np.arange(len(symbols))<polymer_atoms)&(symbols!='H')))


def hb_graph(xyz,state,box,rmax=3.3,angle_min=130.):
    """Directed O-H...O bonds. O-O cutoff and angle at hydrogen; unique O pairs."""
    o,h=state['o'],state['h']; n=len(o)
    loc=np.full(len(xyz),-1,int);loc[o]=np.arange(n)
    pairs=cKDTree(np.mod(xyz[o],box),boxsize=box).query_pairs(rmax,output_type='ndarray')
    bond=np.zeros((n,n),bool);angle=np.full((n,n),np.nan)
    if not len(pairs): return bond,angle,loc
    d=np.r_[pairs[:,0],pairs[:,1]];a=np.r_[pairs[:,1],pairs[:,0]]
    # At most three assigned H per oxygen in these trajectories; handle more explicitly.
    for rank in range(int(state['counts'][o].max(initial=0))):
        chosen=np.full(n,-1,int)
        order=np.flatnonzero(state['kind']==1)
        # Sort H by parent once; select rank without a nested donor/acceptor loop.
        order=order[np.argsort(state['parent'][order],kind='stable')]
        parents=state['parent'][order]
        starts=np.r_[0,1+np.flatnonzero(np.diff(parents))] if len(parents) else np.array([],int)
        ends=np.r_[starts[1:],len(order)]
        good=(ends-starts)>rank
        if not np.any(good): continue
        chosen[loc[parents[starts[good]]]]=h[order[starts[good]+rank]]
        take=chosen[d]>=0;dd=d[take];aa=a[take];hh=chosen[dd]
        u=mic(xyz[o[dd]]-xyz[hh],box);v=mic(xyz[o[aa]]-xyz[hh],box)
        den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        cs=np.divide(np.einsum('ij,ij->i',u,v),den,out=np.ones(len(den)),where=den>0)
        ang=np.degrees(np.arccos(np.clip(cs,-1,1)))
        old=angle[dd,aa];angle[dd,aa]=np.fmax(old,ang)
    bond=np.isfinite(angle)&(angle>=angle_min)
    return bond,angle,loc


def neighbours(site,xyz,state,box,hb,loc):
    idx=int(loc[site]);water=state['water'];wi=loc[water]
    acc=water[hb[wi,idx]];don=water[hb[idx,wi]]
    incoming=state['o'][hb[:,idx]];outgoing=state['o'][hb[idx]]
    dcat=np.linalg.norm(mic(xyz[state['cat']]-xyz[site],box),axis=1)
    dwater=np.linalg.norm(mic(xyz[water]-xyz[site],box),axis=1)
    # Geometric planarity of four accepted donors, separately from count.
    planar=np.nan
    if len(acc)==4:
        u=mic(xyz[acc]-xyz[site],box);u/=np.linalg.norm(u,axis=1)[:,None]
        planar=float(np.linalg.eigvalsh(u.T@u)[0]/4.)
    oh_h=state['h'][(state['kind']==1)&(state['parent']==site)]
    oh_nearest_angle=np.nan
    if len(oh_h)==1 and len(acc):
        u=mic(xyz[oh_h[0]]-xyz[site],box);v=mic(xyz[acc]-xyz[site],box)
        cs=(v@u)/(np.linalg.norm(v,axis=1)*np.linalg.norm(u))
        oh_nearest_angle=float(np.degrees(np.arccos(np.clip(cs,-1,1))).min())
    return dict(h_count=int(state['counts'][site]),n_acc_water=len(acc),n_don_water=len(don),
                n_acc_all=len(incoming),n_don_all=len(outgoing),n_distinct_HB_water=len(set(acc)|set(don)),
                four_accepted_external_donated=int(len(acc)==4 and len(set(don)-set(acc))>0),
                n_water_4p5=int(np.sum((dwater<4.5)&(water!=site))),
                n_water_5p5=int(np.sum((dwater<5.5)&(water!=site))),
                d_cation_min=float(dcat.min()) if len(dcat) else np.nan,
                n_cation_4p0=int(np.sum(dcat<4.0)),n_cation_3p8=int(np.sum(dcat<3.8)),
                n_other_OH_4p5=int(np.sum((np.linalg.norm(mic(xyz[state['oh']]-xyz[site],box),axis=1)<4.5)&(state['oh']!=site))),
                d_polymer_heavy_min=float(np.linalg.norm(mic(xyz[state['poly_heavy']]-xyz[site],box),axis=1).min()) if len(state['poly_heavy']) else np.nan,
                four_donor_planarity=planar,OH_nearest_donor_angle_deg=oh_nearest_angle,
                four_accepted_with_donated=int(len(acc)==4 and len(don)>0),
                three_accepted_with_donated=int(len(acc)==3 and len(don)>0),
                three_accepted_dangling=int(len(acc)==3 and len(don)==0))


def pair_environment(A,B,X,carrier,xyz,state,box,hb,angle,loc,rmax,collect_candidates=True):
    result={};candidate_rows=[]
    for label,site,other in [('A',A,B),('B',B,A)]:
        result.update({label+'_'+k:v for k,v in neighbours(site,xyz,state,box,hb,loc).items()})
        water=state['water'];valid=water[~np.isin(water,[A,B])]
        ds=np.linalg.norm(mic(xyz[valid]-xyz[site],box),axis=1)
        donors=valid[hb[loc[valid],loc[site]]]
        result[label+'_n_candidates']=len(donors)
        result[label+'_n_alternatives']=int(np.sum(donors!=X))
        result[label+'_alternative_ids']=';'.join(map(str,sorted(map(int,donors[donors!=X]))))
        result[label+'_X_eligible']=int(X in donors)
        if X>=0:
            result[label+'_X_distance_A']=float(np.linalg.norm(mic(xyz[X]-xyz[site],box)))
            result[label+'_X_angle_deg']=float(angle[loc[X],loc[site]])
        else:
            result[label+'_X_distance_A']=np.nan;result[label+'_X_angle_deg']=np.nan
        alt=valid[valid!=X]
        ad=np.linalg.norm(mic(xyz[alt]-xyz[site],box),axis=1)
        result[label+'_nearest_alternative_water_A']=float(ad.min()) if len(ad) else np.nan
        # Keep all waters in shell, plus historical X even when geometrically remote.
        pool=set(map(int,valid[ds<=4.5]))
        if X>=0: pool.add(int(X))
        for C in sorted(pool) if collect_candidates else []:
            dc=np.linalg.norm(mic(xyz[state['cat']]-xyz[C],box),axis=1)
            others=state['oh'][state['oh']!=carrier]
            other_hb=int(np.sum(hb[loc[C],loc[others]])) if len(others) else 0
            candidate_rows.append(dict(side=label,side_atom=site,candidate_atom=C,
                is_previous=int(C==X),is_water=int(C in state['water']),
                eligible=int(C in donors),distance_A=float(np.linalg.norm(mic(xyz[C]-xyz[site],box))),
                donor_angle_deg=float(angle[loc[C],loc[site]]),
                n_cation_4p0=int(np.sum(dc<4.0)),
                d_cation_min=float(dc.min()) if len(dc) else np.nan,
                donates_to_other_OH=other_hb))
    result['carrier_side']=('A' if carrier==A else 'B' if carrier==B else 'outside')
    result['X_is_water']=int(X in state['water']) if X>=0 else np.nan
    # Forward relay: water donating to B, forward relative to historical A->B.
    axis=mic(xyz[B]-xyz[A],box);norm=np.linalg.norm(axis)
    cand=state['water'][~np.isin(state['water'],[A,B])]
    cand=cand[hb[loc[cand],loc[B]]]
    v=mic(xyz[cand]-xyz[B],box);lens=np.linalg.norm(v,axis=1)
    co=(v@axis)/(np.maximum(lens,1e-15)*max(norm,1e-15))
    forward=cand[co>0.5];result['n_forward_relays']=len(forward)
    two=0
    for C in forward:
        D=state['water'][~np.isin(state['water'],[A,B,C])]
        D=D[hb[loc[D],loc[C]]]
        u=mic(xyz[C]-xyz[B],box);v=mic(xyz[D]-xyz[C],box)
        cs=(v@u)/(np.maximum(np.linalg.norm(v,axis=1),1e-15)*np.linalg.norm(u))
        two+=int(np.any(cs>0.5))
    result['n_two_step_relays']=two
    return result,candidate_rows


def pair_catalog(events,dt):
    """Maximal consecutive unordered pairs; entries excluded, exits included in g."""
    events=events.sort_values(KEY+['frame','event_id']).copy()
    require(events.event_id.is_unique,'Duplicate event IDs')
    rows=[];pid=0
    for key,g in events.groupby(KEY,sort=False):
        g=g.sort_values(['frame','event_id']);idx=g.index.to_numpy();old=g.old.to_numpy(int);new=g.new.to_numpy(int)
        fr=g.frame.to_numpy(int);vec=g[VEC].to_numpy(float)
        require(np.all(np.diff(fr)>0),'Multiple same-frame events for one walker/epoch')
        require(np.array_equal(old[1:],new[:-1]),f'Broken source carrier chain: {key}')
        edges=np.sort(np.c_[old,new],axis=1)
        starts=np.r_[0,1+np.flatnonzero(np.any(edges[1:]!=edges[:-1],axis=1))]
        pref=np.vstack([np.zeros(3),np.cumsum(vec,axis=0)])
        groupids=np.arange(pid,pid+len(starts));pid+=len(starts)
        for m,i in enumerate(starts):
            j=int(starts[m+1]) if m+1<len(starts) else len(g)
            events.loc[idx[i:j],'pair_id']=int(groupids[m])
            A=int(old[i]);B=int(new[i]);X=-1
            if m:
                prev=set(edges[starts[m-1]]);shared=prev&set(edges[i])
                require(len(shared)==1,'Nonadjacent pair chain')
                A=int(next(iter(shared)));B=int(next(iter(set(edges[i])-{A})))
                X=int(next(iter(prev-{A})))
            complete=j<len(g)
            fate='unclassified';side=-1;Y=-1
            if complete:
                side=int(old[j]);Y=int(new[j])
                if X>=0:
                    fate='exact_return' if side==A and Y==X else 'branch_back' if side==A else 'onward'
            row=dict(zip(KEY,map(int,key)));row.update(pair_id=int(groupids[m]),
                previous_pair_id=int(groupids[m-1]) if m else -1,
                next_pair_id=int(groupids[m+1]) if complete else -1,
                entry_event_id=int(g.event_id.iloc[i]),exit_event_id=int(g.event_id.iloc[j]) if complete else -1,
                entry_frame=int(fr[i]),exit_frame=int(fr[j]) if complete else -1,
                block=int(g.block.iloc[i]),A=A,B=B,X=X,Y=Y,exit_side_atom=side,
                fate=fate,n_raw_hops=j-int(i),right_censored=int(not complete),
                residence_ps=float((fr[j]-fr[i])*dt) if complete else np.nan,
                reward_valid=int(complete and int(g.block.iloc[i])>=0 and g.block.iloc[i]==g.block.iloc[j]))
            if complete:
                v=pref[j+1]-pref[i+1];q=vec[j];a=v-q
                row.update({f'g_{axis}':v[k] for k,axis in enumerate('xyz')})
                row.update(g2=float(v@v),internal2=float(a@a),terminal2=float(q@q),internal_terminal2=float(2*a@q))
                require(np.isclose(v@v,a@a+q@q+2*a@q),'Pair vector closure failed')
                if set(['Rveh_x','Rveh_y','Rveh_z'])<=set(g):
                    veh=g[['Rveh_x','Rveh_y','Rveh_z']].iloc[j].to_numpy(float)-g[['Rveh_x','Rveh_y','Rveh_z']].iloc[i].to_numpy(float)
                    require(np.isfinite(veh).all(),'Missing cumulative vehicular reward')
                    row.update({f'v_{axis}':veh[k] for k,axis in enumerate('xyz')})
                    row['v2']=float(veh@veh);row['cross2']=float(2*v@veh)
                    row['total2']=float((v+veh)@(v+veh))
            rows.append(row)
    events['pair_id']=events.pair_id.astype(np.int64)
    return events,pd.DataFrame(rows)
