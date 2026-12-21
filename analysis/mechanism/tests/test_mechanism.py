import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mechanism.core import *
from calculate import run
from analyse import run as analyse,correlation_partition,FEATURES,sequences
from matched_reference import window_sums,run as matched
from combine_transport import run as combine
from validate import validate
from collect import collect


def fixture(root,environment='AEM'):
 root=Path(root);root.mkdir(exist_ok=True)
 if environment=='KOH':
  box=np.full(3,14.4054)
  grid=np.asarray([[1+2.7*i,1+2.7*j,1+2.7*k] for k in range(4) for j in range(5) for i in range(5)],float)
  # A,B,C,X form a square and are nonconsecutive atom IDs.
  O=grid[:99];A,B,C,X=0,1,6,5
 else:
  box=np.full(3,20.);O=np.asarray([[5,5,5],[7.6,5,5],[7.6,7.6,5],[5,7.6,5]],float);A,B,C,X=0,1,2,3
 nO=len(O);nh=2*nO-1
 symbols=np.asarray(['O']*nO+['H']*nh+(['K'] if environment=='KOH' else []),dtype='U2')
 sites=[X,A,B,A,B,C,B,A,X,A,B,A,X]
 times=[2,4,5,6,8,9,12,13,15,17,18,19]
 specs=list(zip(times,sites[:-1],sites[1:]))
 xyzs=[];carriers=[];raw=[];site=X;alloc={};hh=nO
 for atom in range(nO):
  count=1 if atom==site else 2;alloc[atom]=list(range(hh,hh+count));hh+=count
 require(hh==nO+nh,'fixture counts')
 events={f:(old,new) for f,old,new in specs}
 # Repeat square sequence in second half. Last frame carrier X equals initial.
 events.update({f+20:(old,new) for f,old,new in specs})
 lastH=None
 for f in range(40):
  if f in events:
   old,new=events[f];require(site==old,'fixture chain')
   H=alloc[new].pop();alloc[old].append(H);site=new;lastH=(H,old,new)
  xyz=np.zeros((len(symbols),3));xyz[:nO]=O
  if environment=='KOH':xyz[-1]=[12.8,12.8,12.8]
  for atom,hs in alloc.items():
   for j,h in enumerate(hs):xyz[h]=O[atom]+[0,0,.96 if j==0 else -.96]
  if f+1 in events:
   old,new=events[f+1];H=alloc[new][-1];u=mic(O[old]-O[new],box);u/=np.linalg.norm(u);xyz[H]=O[new]+.96*u
  if f in events:
   H,old,new=lastH;u=mic(O[new]-O[old],box);u/=np.linalg.norm(u);xyz[H]=O[old]+.96*u
  xyz+=np.array([.002*f,0,0]);xyzs.append(xyz);carriers.append(site)
  if f in events:
   old,new=events[f];v=mic(O[new]-O[old],box)
   raw.append(dict(event_id=len(raw),frame=f,walker=0,epoch=0,segment=int(f>=20) if environment=='AEM' else 0,
    source_frame=f+int(f>=20) if environment=='AEM' else f,event_type='aq_to_aq',old_site_atom=old,new_site_atom=new,
    dstr_x_A=v[0],dstr_y_A=v[1],dstr_z_A=v[2],A_old_O=old,B_new_O=new))
 if environment=='AEM':
  sf=np.r_[np.arange(20),np.arange(21,41)];seq=xyzs[:20]+[xyzs[19]]+xyzs[20:]
 else:sf=np.arange(40);seq=xyzs
 traj=root/'traj.xyz'
 with traj.open('w') as f:
  for source,xyz in enumerate(seq):
   stored=min(source,19) if environment=='AEM' and source==20 else source-int(environment=='AEM' and source>=21)
   f.write(f'{len(symbols)}\nTimestep: {(stored%20)*10}\n')
   for atom,r in zip(symbols,xyz):f.write(f'{atom} {r[0]} {r[1]} {r[2]}\n')
 events_path=root/'source_events.csv.gz';pd.DataFrame(raw).to_csv(events_path,index=False)
 prov=root/'prov.json';dump(prov,{'config':{'expected_polymer_h':0}})
 c=dict(id='1koh' if environment=='KOH' else 'AEM_fixture',environment=environment,n_defects=1,
  trajectory=str(traj),events=str(events_path),events_sha256=sha(events_path),provenance=str(prov),
  atoms=len(symbols),dt_ps=.005,block_ps=.05,polymer_atoms=0,box_A=box.tolist(),identity_source='synthetic fixture')
 if environment=='KOH':
  diag=root/'diag.csv';pd.DataFrame([{'n_frames':40,'n_events_catalogued':24,'n_events_complete_blocks':24}]).to_csv(diag,index=False);c['diagnostics']=str(diag)
 else:
  cache=root/'cache.h5';c['cache']=str(cache)
  with h5py.File(cache,'w') as h:
   h.attrs['schema_version']='0.4.0';h.attrs['cell_A']=np.diag(box)
   h['topology/symbols']=symbols.astype('S2');h['topology/reference_c_for_h']=np.full(nh,-1)
   h['frames/source_frame']=sf;h['frames/segment_id']=np.repeat([0,1],20)
   h['frames/step']=np.tile(np.arange(20)*10,2)
   h['frames/n_aq']=np.ones(40,int);h['frames/n_aq_1h']=np.ones(40,int);h['frames/n_mem']=np.zeros(40,int)
   h['walkers/active_aqueous']=np.ones((40,1),bool);h['walkers/site_atom']=np.asarray(carriers)[:,None]
   h['walkers/epoch']=np.zeros((40,1),int)
   r=np.zeros((40,1,3))
   for row in raw:r[row['frame'],0]=[row['dstr_x_A'],row['dstr_y_A'],row['dstr_z_A']]
   r[:20]=np.cumsum(r[:20],axis=0);r[20:]=np.cumsum(r[20:],axis=0)
   h['walkers/Rstr_A']=r.astype('f4');h['walkers/Rveh_A']=np.c_[np.arange(40)*.002,np.zeros((40,2))][:,None,:]
 if environment=='AEM':
  pd.DataFrame([dict(block=i,n_raw_hops=sum(i*10<=r['frame']<(i+1)*10 for r in raw),exposure_ps=.05) for i in range(4)]).to_csv(root/'AEM_transport_blocks.csv',index=False)
  (root/'pbc').write_text('20 0 0\n0 20 0\n0 0 20\n')
  dump(root/'report.json',dict(passed=True,checks=[dict(passed=True)]))
  c['pbc']=str(root/'pbc');c['source_report']=str(root/'report.json')
 return c

class MechanismTests(unittest.TestCase):
 def test_pair_reward_and_exact_return(self):
  old=[3,0,1,0,1,2,1,0,3,0,1,0];new=[0,1,0,1,2,1,0,3,0,1,0,3]
  pos=np.array([[0,0,0],[2,0,0],[2,2,0],[0,2,0]],float)
  vec=pos[new]-pos[old]
  e=pd.DataFrame(dict(event_id=np.arange(12),frame=np.arange(1,13),walker=0,epoch=0,segment=0,block=0,old=old,new=new,dx=vec[:,0],dy=vec[:,1],dz=vec[:,2]))
  e,p=pair_catalog(e,.005)
  for row in p[p.right_censored==0].itertuples():
   subset=e[(e.frame>row.entry_frame)&(e.frame<=row.exit_frame)]
   self.assertTrue(np.allclose([row.g_x,row.g_y,row.g_z],subset[VEC].sum()))
  self.assertIn('exact_return',set(p.fate))
  # Exact return is A->X; B->X remains onward, never exact return.
  e2=pd.DataFrame(dict(event_id=[0,1,2],frame=[1,2,3],walker=0,epoch=0,segment=0,block=0,
     old=[3,0,1],new=[0,1,3],dx=[1,1,1],dy=0,dz=0))
  _,p2=pair_catalog(e2,.005);self.assertEqual(p2.iloc[1].fate,'onward')
  bad=e.copy();bad.loc[bad.index[2],'old']=4
  with self.assertRaises(ValueError):pair_catalog(bad,.005)

 def test_hbond_angle_and_pbc(self):
  symbols=np.array(['O','O','H','H','H']);xyz=np.array([[2,2,2],[4.6,2,2],[2,2,2.96],[3.64,2,2],[4.6,2,2.96]])
  box=np.full(3,20.);s=chemistry(xyz,symbols,box);hb,a,loc=hb_graph(xyz,s,box)
  self.assertTrue(hb[1,0]);self.assertAlmostEqual(a[1,0],180.)
  shifted=xyz.copy();shifted[1]-=box;shifted[3]-=box;shifted[4]-=box
  s2=chemistry(shifted,symbols,box);hb2,a2,_=hb_graph(shifted,s2,box)
  self.assertTrue(np.array_equal(hb,hb2));self.assertTrue(np.allclose(a,a2,equal_nan=True))

 def test_aem_parent_reference(self):
  symbols=np.array(['C','O','H']);xyz=np.array([[0,0,0],[4,0,0],[.9,0,0]],float)
  s=chemistry(xyz,symbols,np.full(3,20.),polymer_atoms=1,reference_c=np.array([0]))
  self.assertEqual(s['kind'][0],2);self.assertEqual(s['counts'][1],0)

 def test_matched_censoring_and_self(self):
  R=np.zeros((6,1,3));R[:,0,0]=[0,1,0,1,2,3];Q=np.arange(6.)[:,None]
  active=np.ones((6,1),bool);epoch=np.array([0,0,1,1,1,1])[:,None]
  z=window_sums(R,Q,active,epoch,2,1)
  self.assertEqual(z['n_windows'],2);self.assertAlmostEqual(z['Q_self_A2'],2.)
  self.assertAlmostEqual(z['MSD_A2'],z['Q_self_A2']+z['mutual_A2'])

 def test_end_to_end_both_sources_and_restart(self):
  for env in ['AEM','KOH']:
   with self.subTest(environment=env),tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);c=fixture(root,env);run(c,root/'geometry',stride=2,progress=100000)
    validate(root/'geometry')
    analyse(root/'geometry',root/'analysis',kmax=5,bootstrap=100)
    matched(root/'geometry',root/'matched',lags=[.01,.02,.03],stride=2)
    d=json.loads((root/'geometry/DONE.json').read_text());self.assertEqual(d['n_events'],24)
    ev=pd.read_csv(root/'geometry/events.csv.gz');self.assertTrue(np.all(np.isfinite(ev[VEC])))
    self.assertTrue(np.allclose(ev.Rveh_x,ev.frame*.002,atol=1e-8))
    pp=pd.read_csv(root/'geometry/pairs.csv.gz');valid=pp[pp.reward_valid==1]
    self.assertTrue(np.allclose(valid.g2,valid.internal2+valid.terminal2+valid.internal_terminal2))
    self.assertTrue((root/'analysis/availability_reference.csv').is_file())
    if env=='AEM':
     self.assertTrue(np.all(ev[ev.frame>=20].source_frame==ev[ev.frame>=20].frame+1))
     self.assertTrue((pp.groupby(KEY).segment.nunique()==1).all())
    # Output protection and source-hash guard.
    with self.assertRaises(ValueError):run(c,root/'geometry')
    bad=dict(c,events_sha256='wrong')
    with self.assertRaises(ValueError):run(bad,root/'bad')

 def test_canonical_aem_assignment_equivalence(self):
  import importlib.util
  spec=importlib.util.spec_from_file_location('aem_reference',ROOT/'vendor/aem_master_v040.py')
  module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
  module._d2_mic=module._d2_mic.py_func
  rng=np.random.default_rng(81)
  base=np.array([[0,0,0],[.9,0,0],[5,5,5],[7.6,5,5],[6.6,5,5],[5,5,5.96],[7.6,5,5.96]],float)
  symbols=np.array(['C','H','O','O','H','H','H']);h=np.flatnonzero(symbols=='H');o=np.flatnonzero(symbols=='O');ref=np.array([0,-1,-1,-1]);box=np.full(3,20.)
  for _ in range(20):
   xyz=base+rng.normal(scale=.12,size=base.shape)
   parent,kind,*_=module.assign_h_parents.py_func(xyz,h,o,ref,box,1.3,1.35)
   state=chemistry(xyz,symbols,box,polymer_atoms=2,reference_c=ref)
   self.assertTrue(np.array_equal(parent,state['parent']));self.assertTrue(np.array_equal(kind,state['kind']))

 def test_weighted_correlation_partition(self):
  rng=np.random.default_rng(91);n=80;old=[0];new=[1]
  for i in range(1,n):
   old.append(new[-1]);new.append(int(rng.choice([j for j in range(4) if j!=old[-1]])))
  v=rng.normal(size=(n,3));rv=np.cumsum(rng.normal(size=(n,3)),axis=0)
  e=pd.DataFrame(dict(event_id=np.arange(n),frame=np.arange(1,n+1),old=old,new=new,segment=0,walker=0,epoch=0,block=0,
    dx=v[:,0],dy=v[:,1],dz=v[:,2],Rveh_x=rv[:,0],Rveh_y=rv[:,1],Rveh_z=rv[:,2]))
  _,p=pair_catalog(e,.005)
  geo=pd.DataFrame({'pair_id':p.pair_id,'phase':'entry_post',**{f:rng.integers(0,6,len(p)) for f in FEATURES}})
  z=correlation_partition(p,geo,6)
  for k in range(7):
   total=0.;N=int((p.reward_valid==1).sum())
   for g in sequences(p):
    a=g[['g_x','g_y','g_z']].to_numpy()
    if len(a)>k:total+=np.einsum('ij,ij->',a[:len(a)-k],a[k:])
   estimate=z[(z.k==k)&(z.feature==FEATURES[0])].G_contribution_A2.sum()
   self.assertAlmostEqual(estimate,total/N)

 def test_epochs_and_blocks_prevent_pair_bridging(self):
  e=pd.DataFrame(dict(event_id=[0,1,2,3],frame=[1,3,5,7],old=[0,1,0,2],new=[1,0,2,0],
   segment=0,walker=0,epoch=[0,0,0,1],block=[0,0,1,1],dx=1.,dy=0.,dz=0.))
  _,p=pair_catalog(e,.005)
  self.assertEqual(int(p.reward_valid.sum()),0)
  self.assertTrue((p[p.epoch==1].X==-1).all())

 def test_full_transport_combination(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);c=fixture(root,'KOH');c['dt_ps']=5.;c['block_ps']=50.
   run(c,root/'geometry',stride=2,progress=100000)
   analyse(root/'geometry',root/'analysis',kmax=5,bootstrap=100)
   matched(root/'geometry',root/'matched',lags=[10,20,30,40],stride=2)
   combine(root)
   t=pd.read_csv(root/'transport_factors.csv')
   self.assertGreater(len(t),0);self.assertTrue(np.max(abs(t.factorization_residual))<1e-12)
   self.assertTrue(np.allclose(t.f_eff_exposure,t.f_matched*t.reference_selection_ratio))
   base=root/'for_collection';base.mkdir();(base/c['id']).symlink_to(root,target_is_directory=True)
   dump(root/'manifest.json',{'conditions':[c]})
   collect(root/'manifest.json',base,root/'collected')
   self.assertTrue((root/'collected/mechanism_overview.pdf').is_file())


if __name__=='__main__':unittest.main(verbosity=2)
