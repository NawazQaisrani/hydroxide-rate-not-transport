#!/usr/bin/env python3
"""One XYZ pass per condition; source event identities are never redetected."""
from __future__ import annotations
import argparse,contextlib,csv,gzip,json,re,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from mechanism.core import *

class Writer:
 def __init__(self,path):self.handle=gzip.open(path,'wt',newline='');self.writer=None
 def add(self,row):
  if self.writer is None:
   self.writer=csv.DictWriter(self.handle,fieldnames=list(row));self.writer.writeheader()
  self.writer.writerow(row)
 def close(self):self.handle.close()

def source(c):
 raw=pd.read_csv(c['events'])
 if c['environment']=='KOH':
  required=['event_id','frame','walker','A_old_O','B_new_O']
  require(set(required)<=set(raw),'KOH Stage3 schema differs')
  if 'complete_block' in raw:require(set(raw.complete_block.unique())<=set([0,1]),'Bad block flag')
  # Indices are oxygen-local in Stage3; converted after the first XYZ frame.
  e=pd.DataFrame(dict(event_id=raw.event_id,frame=raw.frame,walker=raw.walker,old=raw.A_old_O,new=raw.B_new_O))
  e['segment']=0;e['epoch']=0;e['source_frame']=e.frame
  diag=pd.read_csv(c['diagnostics']);require(len(diag)==1,'Expected one Stage3 diagnostic row')
  n=int(diag.n_frames.iloc[0]);sf=np.arange(n);seg=np.zeros(n,int)
  h5=None
 else:
  required=['event_id','frame','walker','epoch','segment','source_frame','event_type','old_site_atom','new_site_atom']
  require(set(required)<=set(raw),'AEM raw event schema differs')
  raw=raw[raw.event_type=='aq_to_aq'].copy()
  e=raw.rename(columns={'old_site_atom':'old','new_site_atom':'new','dstr_x_A':'dx','dstr_y_A':'dy','dstr_z_A':'dz'})
  e=e[['event_id','frame','walker','epoch','segment','source_frame','old','new',*VEC]].copy()
  h5=h5py.File(c['cache'],'r')
  require(h5.attrs['schema_version']=='0.4.0','Unexpected AEM cache schema')
  sf=h5['frames/source_frame'][:].astype(int);seg=h5['frames/segment_id'][:].astype(int);n=len(sf)
  require(np.array_equal(sf[e.frame],e.source_frame),'AEM source-frame mapping differs')
 require(e.event_id.is_unique and len(e)>0,'Empty/duplicate event ledger')
 require(np.all((e.frame>=1)&(e.frame<n)),'Event outside available frame range')
 require(np.all((e.walker>=0)&(e.walker<c['n_defects'])),'Unresolved walker IDs')
 # Unique global blocks, complete within each physical segment. Incomplete tails excluded.
 bf=int(round(c['block_ps']/c['dt_ps']));require(np.isclose(bf*c['dt_ps'],c['block_ps']),'Fractional block length')
 frameblock=np.full(n,-1,int);blocks=[]
 cuts=np.r_[0,1+np.flatnonzero(np.diff(seg)),n]
 require(len(np.unique(seg))==len(cuts)-1,'Noncontiguous segment IDs')
 for lo,hi in zip(cuts[:-1],cuts[1:]):
  for start in range(int(lo),int(hi)-bf+1,bf):
   bid=len(blocks);frameblock[start:start+bf]=bid
   blocks.append(dict(block=bid,segment=int(seg[start]),start=start,stop=start+bf))
 e['block']=frameblock[e.frame]
 return e.reset_index(drop=True),h5,sf,seg,frameblock,blocks

def run(c,out,stride=4,max_frames=None,rmax=3.3,angle=130.,progress=10000):
 require(stride>=1 and rmax>0 and 0<angle<180,'Invalid geometry/cadence')
 require(not out.exists(),f'Output exists: {out}')
 if 'source_result_root' in c:
  require(not out.resolve().is_relative_to(Path(c['source_result_root']).resolve()),'Output must be outside the validated source result directory')
 require(sha(c['events'])==c['events_sha256'],'Source event catalogue changed since manifest creation')
 signatures={}
 for key in ['trajectory','cache','provenance','diagnostics','events']:
  if key in c:
   f=Path(c[key]);s=f.stat();signatures[key]=(s.st_size,s.st_mtime_ns)
   if key+'_size' in c:require(signatures[key]==(c[key+'_size'],c[key+'_mtime_ns']),f'{key} changed since manifest creation')
 e,h5,sf,seg,frameblock,blocks=source(c)
 try:
  n=len(sf);stop=min(n,max_frames) if max_frames else n;pilot=stop<n
  e=e[e.frame<stop].reset_index(drop=True);require(len(e)>0,'Pilot contains no transfers')
  blocks=[b for b in blocks if b['stop']<=stop]
  accepted=set(b['block'] for b in blocks);frameblock[~np.isin(frameblock,list(accepted))]=-1;e['block']=frameblock[e.frame]
  # Build a provisional pair catalogue: geometry later supplies KOH signed vectors.
  if c['environment']=='KOH':
   for v in VEC:e[v]=0.
  e,pairs=pair_catalog(e,c['dt_ps'])
  e=e.sort_values(['frame','event_id']).reset_index(drop=True)
  for rv in ['Rveh_x','Rveh_y','Rveh_z']:e[rv]=np.nan
  probes=np.arange(0,stop,stride,dtype=int);probes=probes[frameblock[probes]>=0]
  events_by_frame={int(f):g.index.to_numpy() for f,g in e.groupby('frame',sort=False)}
  pre_by_frame={int(f-1):g.index.to_numpy() for f,g in e.groupby('frame',sort=False) if seg[f-1]==seg[f]}
  needed=np.unique(np.r_[0,e.frame.to_numpy(),np.asarray(list(pre_by_frame)),probes])
  geometry_frames=set(map(int,needed))
  # KOH: parse all frames to integrate the old carrier's vehicular motion exactly.
  if h5 is None:needed=np.arange(stop,dtype=int)
  source_to_stored=dict(zip(map(int,sf[needed]),map(int,needed)))
  require(len(source_to_stored)==len(needed),'Nonunique source frame mapping')
  box=np.asarray(c.get('box_A',[]),float)
  if h5 is not None:
   cell=np.asarray(h5.attrs['cell_A'],float)
   require(cell.shape==(3,3) and np.allclose(cell,np.diag(np.diag(cell))),'Only orthorhombic cells supported')
   box=np.diag(cell);topo=h5['topology/symbols'][:].astype('U2');ref=h5['topology/reference_c_for_h'][:]
  else:topo=None;ref=None
  require(box.shape==(3,) and (box>2*5.5).all(),'Cell too small for 5.5 A shells')
  event_seq={int(w):(g.sort_values('frame').frame.to_numpy(int),g.sort_values('frame').old.to_numpy(int),g.sort_values('frame').new.to_numpy(int)) for w,g in e.groupby('walker')}
  pair_lookup=pairs.set_index('pair_id');pairseq={key:g.sort_values('entry_frame') for key,g in pairs.groupby(KEY,sort=False)}
  entry_by_event={int(row.entry_event_id):row for row in pairs.itertuples()}
  exit_by_event={int(row.exit_event_id):row for row in pairs.itertuples() if row.exit_event_id>=0}
  out.mkdir(parents=True);(out/'RUNNING').write_text('Incomplete until DONE.json exists\n')
  writers={name:Writer(out/(name+'.csv.gz')) for name in ['transfer_geometry','pair_geometry','candidates','equilibrium','connection_time']}
  t0=time.time();described=0;max_jump_error=0.;chem_checks=0
  Rveh=np.zeros((c['n_defects'],3));prev_xyz=None;prev_sites=None
  for source_frame,symbols,xyz,comment in selected_xyz(c['trajectory'],c['atoms'],sf[needed]):
   f=source_to_stored[source_frame]
   if topo is None:
    topo=symbols.copy();oids=np.flatnonzero(topo=='O')
    require(len(oids)==(99 if c['id']=='1koh' else 98 if c['id']=='2koh' else 96 if c['id']=='4koh' else 90 if c['id']=='10koh' else 82 if c['id']=='18koh' else 75),'KOH oxygen count differs')
    e['old']=oids[e.old.to_numpy(int)];e['new']=oids[e.new.to_numpy(int)]
    # Pair labels were oxygen-local: convert every atom label once.
    for k in ['A','B','X','Y','exit_side_atom']:
     ids=pairs[k].to_numpy(int);valid=ids>=0;ids[valid]=oids[ids[valid]];pairs[k]=ids
    pair_lookup=pairs.set_index('pair_id');pairseq={key:g.sort_values('entry_frame') for key,g in pairs.groupby(KEY,sort=False)}
    entry_by_event={int(r.entry_event_id):r for r in pairs.itertuples()};exit_by_event={int(r.exit_event_id):r for r in pairs.itertuples() if r.exit_event_id>=0}
    event_seq={int(w):(g.sort_values('frame').frame.to_numpy(int),g.sort_values('frame').old.to_numpy(int),g.sort_values('frame').new.to_numpy(int)) for w,g in e.groupby('walker')}
   require(np.array_equal(symbols,topo),f'Atom order changed at source {source_frame}')
   if h5 is None:
    if f==0:
     state=chemistry(xyz,topo,box)
     sites=np.full(c['n_defects'],-1,int)
     for w,(frames,olds,news) in event_seq.items():sites[w]=int(olds[0])
     missing=np.flatnonzero(sites<0);used=set(sites[sites>=0])
     initial=state['oh']
     if len(initial)!=c['n_defects']:
      O=state['aq'];H=state['h'];dist=np.linalg.norm(mic(xyz[H,None,:]-xyz[O][None,:,:],box),axis=2)
      char=2-np.sum(1/(1+np.exp(np.clip((dist-1.25)/.05,-60,60))),axis=0)
      initial=O[np.argsort(char)[-c['n_defects']:]]
     remainder=[x for x in initial if x not in used]
     require(len(remainder)==len(missing),'Initial KOH ledger identity mismatch')
     sites[missing]=remainder
    else:
     Rveh+=mic(xyz[prev_sites]-prev_xyz[prev_sites],box)
     sites=prev_sites.copy()
     for i in events_by_frame.get(f,[]):
      row=e.iloc[i];w=int(row.walker)
      require(sites[w]==int(row.old),'KOH old-carrier chain mismatch')
      sites[w]=int(row.new)
      e.loc[i,['Rveh_x','Rveh_y','Rveh_z']]=Rveh[w]
    prev_xyz=xyz.copy();prev_sites=sites.copy()
    active=np.ones(c['n_defects'],bool);epochs=np.zeros(c['n_defects'],int)
    if f not in geometry_frames:continue
   state=chemistry(xyz,topo,box,c['polymer_atoms'],ref)
   if h5 is not None:
    step=re.search(r'Timestep:\s*(-?\d+)',comment)
    require(step is not None and int(step.group(1))==int(h5['frames/step'][f]),'XYZ/cache timestep mismatch')
    require(int(np.sum(2-state['counts'][state['aq']]))==int(h5['frames/n_aq'][f]),'AEM aqueous chemistry mismatch')
    require(int(np.sum(state['counts'][state['aq']]==1))==int(h5['frames/n_aq_1h'][f]),'AEM 1H count mismatch')
    nm=int(json.loads(Path(c['provenance']).read_text())['config']['expected_polymer_h'])-int(np.sum(state['parent']<c['polymer_atoms'])) if chem_checks==0 else expected_poly_h-int(np.sum(state['parent']<c['polymer_atoms']))
    if chem_checks==0:expected_poly_h=int(json.loads(Path(c['provenance']).read_text())['config']['expected_polymer_h'])
    require(nm==int(h5['frames/n_mem'][f]),'AEM membrane charge partition mismatch')
    active=h5['walkers/active_aqueous'][f].astype(bool);sites=h5['walkers/site_atom'][f].astype(int);epochs=h5['walkers/epoch'][f].astype(int)
   else:
    # Same smooth fallback as canonical KOH definition, used only as an audit.
    O=state['aq'];H=state['h'];counts=state['counts'][O];hard=O[counts==1]
    if len(hard)!=c['n_defects']:
     d=np.linalg.norm(mic(xyz[H,None,:]-xyz[O][None,:,:],box),axis=2)
     char=2-np.sum(1/(1+np.exp(np.clip((d-1.25)/.05,-60,60))),axis=0)
     hard=O[np.argsort(char)[-c['n_defects']:]]
    require(set(sites)==set(hard),f'KOH source ledger/geometry identities disagree at frame {f}; do not mix this lineage with published pair results')
   chem_checks+=1
   hb,ang,loc=hb_graph(xyz,state,box,rmax,angle)
   common=dict(condition=c['id'],environment=c['environment'],frame=f,source_frame=source_frame,
               segment=int(seg[f]),block=int(frameblock[f]))
   # Static pre-transfer environments: only current geometry, never future fate features.
   for i in pre_by_frame.get(f,[]):
    row=e.iloc[i];w=int(row.walker);a=int(row.old);b=int(row.new)
    require(active[w] and sites[w]==a and epochs[w]==row.epoch,'Pretransfer walker/epoch mismatch')
    rec={**common,'event_id':int(row.event_id),'walker':w,'epoch':int(row.epoch),'old':a,'new':b}
    for label,site in [('old',a),('donor',b)]:rec.update({label+'_'+k:v for k,v in neighbours(site,xyz,state,box,hb,loc).items()})
    rec['donor_to_old_hbond']=int(hb[loc[b],loc[a]])
    rec['donor_to_old_angle_deg']=float(ang[loc[b],loc[a]])
    rec['OO_distance_A']=float(np.linalg.norm(mic(xyz[b]-xyz[a],box)))
    writers['transfer_geometry'].add(rec)
    if int(row.event_id) in exit_by_event:
     p=exit_by_event[int(row.event_id)]
     env,cands=pair_environment(p.A,p.B,p.X,a,xyz,state,box,hb,ang,loc,rmax)
     ctx={**common,'pair_id':p.pair_id,'phase':'pre_exit','walker':w,'epoch':p.epoch}
     env['actual_exit_eligible']=int(hb[loc[b],loc[a]] and b in state['water'])
     writers['pair_geometry'].add({**ctx,**env})
     for item in cands:writers['candidates'].add({**ctx,**item})
   for i in events_by_frame.get(f,[]):
    row=e.iloc[i];a=int(row.old);b=int(row.new);w=int(row.walker)
    require(active[w] and sites[w]==b and epochs[w]==row.epoch,'Posttransfer walker/epoch mismatch')
    v=mic(xyz[b]-xyz[a],box)
    if c['environment']=='AEM':
     err=float(np.max(np.abs(v-row[VEC].to_numpy(float))));max_jump_error=max(max_jump_error,err)
     require(err<3e-5,'AEM signed jump differs from source ledger')
    else:e.loc[i,VEC]=v
    if h5 is not None:e.loc[i,['Rveh_x','Rveh_y','Rveh_z']]=h5['walkers/Rveh_A'][f,w]
    if int(row.event_id) in entry_by_event:
     p=entry_by_event[int(row.event_id)]
     env,cands=pair_environment(p.A,p.B,p.X,b,xyz,state,box,hb,ang,loc,rmax)
     env['actual_exit_eligible']=np.nan
     ctx={**common,'pair_id':p.pair_id,'phase':'entry_post','walker':w,'epoch':p.epoch}
     writers['pair_geometry'].add({**ctx,**env})
     for item in cands:writers['candidates'].add({**ctx,**item})
    described+=1
   if f%stride==0 and frameblock[f]>=0:
    for w in np.flatnonzero(active):
     carrier=int(sites[w]);key=(int(seg[f]),int(w),int(epochs[w]))
     rec={**common,'walker':int(w),'epoch':int(epochs[w]),'carrier':carrier,
          **neighbours(carrier,xyz,state,box,hb,loc)}
     veh=Rveh[w] if h5 is None else h5['walkers/Rveh_A'][f,w]
     rec.update({f'Rveh_{axis}':float(veh[j]) for j,axis in enumerate('xyz')})
     writers['equilibrium'].add(rec)
     pg=pairseq.get(key)
     if pg is None:continue
     k=np.searchsorted(pg.entry_frame.to_numpy(),f,side='right')-1
     if k<0:continue
     p=pg.iloc[k]
     env,_=pair_environment(int(p.A),int(p.B),int(p.X),carrier,xyz,state,box,hb,ang,loc,rmax,collect_candidates=False)
     writers['connection_time'].add({**common,'pair_id':int(p.pair_id),'walker':int(w),'epoch':int(epochs[w]),
       'age_ps':(f-int(p.entry_frame))*c['dt_ps'],**env})
   if chem_checks%progress==0:
    print(f"{c['id']} selected frames {chem_checks:,}; events {described:,}/{len(e):,}; source frame {source_frame:,}; {time.time()-t0:.0f}s",flush=True)
  for writer in writers.values():writer.close()
  require(described==len(e),'Not all selected events were described')
  for key,value in signatures.items():
   st=Path(c[key]).stat();require((st.st_size,st.st_mtime_ns)==value,f'Input {key} changed during calculation')
  e,pairs=pair_catalog(e,c['dt_ps'])
  cache_pair_error=0.
  if h5 is not None:
   for (_,walker,_),g in pairs[pairs.reward_valid==1].groupby(KEY):
    g=g.sort_values('entry_frame');f0=g.entry_frame.to_numpy(int);f1=g.exit_frame.to_numpy(int)
    before=h5['walkers/Rstr_A'][f0,int(walker)].astype(float)
    after=h5['walkers/Rstr_A'][f1,int(walker)].astype(float)
    direct=g[['g_x','g_y','g_z']].to_numpy(float)
    err=np.abs(after-before-direct);cache_pair_error=max(cache_pair_error,float(err.max(initial=0)))
    # Accepted cache coordinates are float32: use endpoint ULPs, not an arbitrary strict tolerance.
    bound=4*(np.spacing(np.abs(before).astype(np.float32)).astype(float)+np.spacing(np.abs(after).astype(np.float32)).astype(float))+1e-5
    require(np.all(err<=bound),'Raw sum vs AEM cached structural boundary displacement differs beyond cache precision')
  pairs.to_csv(out/'pairs.csv.gz',index=False)
  e.to_csv(out/'events.csv.gz',index=False)
  exposure=[]
  for b in blocks:
   lo,hi=b['start'],b['stop'];aq=np.asarray(h5['frames/n_aq'][lo:hi]) if h5 is not None else np.full(hi-lo,c['n_defects'])
   exposure.append({**b,'exposure_ps':float(aq.sum()*c['dt_ps'])})
  pd.DataFrame(exposure).to_csv(out/'blocks.csv',index=False)
  dump(out/'condition.json',c)
  dump(out/'DONE.json',dict(status='PILOT' if pilot else 'GEOMETRY_COMPLETE',schema='hydroxide-mechanism/1.0',
      condition=c['id'],pilot=pilot,n_events=len(e),n_pairs=len(pairs),selected_frames=chem_checks,
      complete_blocks=len(blocks),max_jump_error_A=max_jump_error,max_cache_pair_rounding_error_A=cache_pair_error,probe_stride_frames=stride,
      probe_dt_ps=stride*c['dt_ps'],hb_distance_A=rmax,hb_angle_deg=angle,
      source_events_sha256=sha(c['events']),calculator_sha256=sha(__file__),
      source_ledger_note=c['identity_source'],elapsed_s=time.time()-t0))
  (out/'RUNNING').unlink();print(f"{c['id']}: GEOMETRY PASS ({'pilot' if pilot else 'full'}); {out}",flush=True)
 finally:
  if h5 is not None:h5.close()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
 p.add_argument('--condition',required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--probe-stride',type=int,default=4);p.add_argument('--max-frames',type=int)
 p.add_argument('--hb-distance',type=float,default=3.3);p.add_argument('--hb-angle',type=float,default=130.)
 a=p.parse_args();items=json.loads(a.manifest.read_text())['conditions'];c=next(x for x in items if x['id']==a.condition)
 run(c,a.out,a.probe_stride,a.max_frames,a.hb_distance,a.hb_angle)
if __name__=='__main__':main()
