#!/usr/bin/env python3
"""Construct complete transfer-pair-residence displacement vectors.

A residence begins immediately after one validated pair escape and ends
immediately after the next escape of the same block-local hydroxide walker.
For residence m the exact vector identity is

    s_m = a_m + g_m,

where a_m is the sum of all within-pair structural jumps and g_m is the
terminal escape jump.  v_m is the complete vehicular displacement over the
same physical interval, including continuous oxygen motion and the terminal
transfer step.  No event labels are inferred: Stage 4 supplies raw events and
P2M supplies validated escape identities and fates.

Stage-4 walker labels are deliberately not used to join events.  The unique
physical fingerprint (frame, A_old_O, B_new_O) is matched to the block-local
walker used by the locked transport definition.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


PROJECT = Path(os.environ.get("KOH_PROJECT_ROOT", ".")).resolve()  # folder holding the KOH results tree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "koh_events"))
import definitions as D  # noqa: E402

STAGE="PCR_pair_cross"
VERSION="0.2.0-candidate"
FATES=("onward","branch_back","exact_return")
S4COLS=["event_id","system","c_M","frame","pre_frame","block","complete_block",
        "walker","A_old_O","B_new_O"]
P2COLS=["mechanism_event_id","central_exit_event_id","pair_fate",
        "escape_event_frame","escape_carrier_O","actual_exit_target_O"]


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def read_required(path: Path, cols: Sequence[str], label: str) -> pd.DataFrame:
    if not path.exists(): raise FileNotFoundError(path)
    head=pd.read_csv(path,nrows=0,compression="infer")
    miss=[c for c in cols if c not in head.columns]
    if miss: raise RuntimeError(f"{label}: missing {miss} in {path}")
    return pd.read_csv(path,usecols=list(cols),compression="infer",low_memory=False)


def stage4_path(base: Path, system: str) -> Path:
    for name in ("stage4_events.csv.gz",f"stage4_events_{system}.csv.gz",
                 "stage4_events.csv",f"stage4_events_{system}.csv"):
        p=base/system/name
        if p.exists(): return p
    raise FileNotFoundError(base/system/"stage4_events.csv.gz")


def load_sources(system: str, stage4_dir: Path, p2m_dir: Path,
                 max_frames: Optional[int]):
    s4p=stage4_path(stage4_dir,system)
    p2p=p2m_dir/system/"P2M_escape_events.csv.gz"
    s4=read_required(s4p,S4COLS,"Stage4")
    p2=read_required(p2p,P2COLS,"P2M")
    for c in [x for x in S4COLS if x not in {"system","c_M"}]:
        s4[c]=pd.to_numeric(s4[c],errors="raise").astype(np.int64)
    for c in [x for x in P2COLS if x != "pair_fate"]:
        p2[c]=pd.to_numeric(p2[c],errors="raise").astype(np.int64)
    p2["pair_fate"]=p2["pair_fate"].astype(str)
    if max_frames is not None:
        s4=s4[s4.frame<int(max_frames)].copy()
        p2=p2[p2.escape_event_frame<int(max_frames)].copy()
    if s4.event_id.duplicated().any() or p2.central_exit_event_id.duplicated().any():
        raise RuntimeError(f"{system}: duplicate event IDs")
    bad=sorted(set(p2.pair_fate)-set(FATES))
    if bad: raise RuntimeError(f"{system}: invalid fates {bad}")
    chk=p2.merge(s4[["event_id","frame","A_old_O","B_new_O"]],
                 left_on="central_exit_event_id",right_on="event_id",how="left",
                 validate="one_to_one",suffixes=("","_s4"))
    mismatch=(chk.event_id.isna() | (chk.escape_event_frame!=chk.frame) |
              (chk.escape_carrier_O!=chk.A_old_O) |
              (chk.actual_exit_target_O!=chk.B_new_O))
    if mismatch.any():
        raise RuntimeError(f"{system}: {int(mismatch.sum())} P2M/Stage4 mismatches")
    return (s4.sort_values(["frame","event_id"]).reset_index(drop=True),
            p2.sort_values("escape_event_frame").reset_index(drop=True),s4p,p2p)


def vec_fields(prefix: str, x: np.ndarray) -> Dict[str,float]:
    return {f"{prefix}_{a}_A":float(x[i]) for i,a in enumerate("xyz")}


def analyse(system: str, root: Path, trajectory_name: str, stage4_dir: Path,
            p2m_dir: Path, outdir: Path, cfg: Mapping[str,object], config_path: Path,
            max_frames: Optional[int], progress: int) -> None:
    meta=D.system_meta(system); box=float(meta["box"]); n_oh=int(meta["n_OH"])
    n_atoms=int(meta["n_atoms"]); c_M=float(meta["c_M"])
    xyz=root/system/trajectory_name
    s4,p2,s4p,p2p=load_sources(system,stage4_dir,p2m_dir,max_frames)
    events: Dict[int,List[object]]=defaultdict(list)
    for r in s4.itertuples(index=False): events[int(r.frame)].append(r)
    escape={int(r.central_exit_event_id):(str(r.pair_fate),int(r.mechanism_event_id))
            for r in p2.itertuples(index=False)}
    bframes=D.block_frames(float(cfg["complete_block_ps"]),D.SAVED_DT_FS)
    target=int(meta["n_frames_hint"])
    if max_frames is not None: target=min(target,int(max_frames))

    Oidx=Hidx=Kidx=None; prevO=prevmask=None; walker_o=None
    V=None; intra=None; last_boundary=None; residence_count=None
    block=None; local=0; nframes=nraw=nfallback=nmismatch=nmissing=nlabeldiff=0
    nesc_seen=0; n_boundary_sequences=0; records=[]

    for frame,symbols,coords in D.iter_xyz(xyz,n_atoms,True,target):
        if Oidx is None: Oidx,Hidx,Kidx=D.species_indices(symbols)
        O,H=coords[Oidx],coords[Hidx]
        mask,_h2o,_cnt,fallback=D.assign_hydroxide(O,H,box,n_oh)
        nfallback+=int(fallback); bid,lf=frame//bframes,frame%bframes
        if lf==0:
            block=int(bid); local=0
            walker_o=np.sort(np.where(mask)[0]).astype(np.int64)
            V=np.zeros((n_oh,3),float); intra=np.zeros((n_oh,3),float)
            last_boundary=[None]*n_oh
            residence_count=np.zeros(n_oh,dtype=np.int64)
        else:
            removed=np.where(prevmask & ~mask)[0]; added=np.where(mask & ~prevmask)[0]
            pairs,bad=D.pair_events(removed,added,prevO,O,box); nmismatch+=int(bad)
            transfer={int(a):int(b) for a,b,_ in pairs}
            rows=events.get(int(frame),[])
            physical={(int(r.A_old_O),int(r.B_new_O)):r for r in rows}
            if len(physical)!=len(rows):
                raise RuntimeError(f"{system}: nonunique (frame,A,B) at {frame}")
            for w in range(n_oh):
                old=int(walker_o[w])
                if old in transfer:
                    new=transfer[old]; jv=D.jump_vectors(prevO,O,old,new,box)
                    V[w]+=jv.dveh; walker_o[w]=new; nraw+=1
                    src=physical.get((old,new))
                    if src is None:
                        nmissing+=1
                    else:
                        if int(src.walker)!=w: nlabeldiff+=1
                        eid=int(src.event_id)
                        if eid in escape:
                            fate,mid=escape[eid]; nesc_seen+=1
                            current={"V":V[w].copy(),"frame":int(frame),"event_id":eid,
                                     "mechanism_event_id":mid,"fate":fate,
                                     "A":old,"B":new}
                            previous=last_boundary[w]
                            if previous is None:
                                n_boundary_sequences+=1
                            if previous is not None:
                                v=V[w]-previous["V"]; a=intra[w].copy(); g=jv.dstr.copy(); s=a+g
                                duration=(int(frame)-int(previous["frame"]))*D.SAVED_DT_FS/1000.0
                                if duration<=0: raise RuntimeError("nonpositive residence duration")
                                rec={"stage":STAGE,"version":VERSION,"system":system,"c_M":c_M,
                                     "n_OH":n_oh,"block_ps":float(cfg["complete_block_ps"]),
                                     "block":block,"block_walker":w,
                                     "residence_index":int(residence_count[w]),
                                     "start_escape_event_id":int(previous["event_id"]),
                                     "end_escape_event_id":eid,
                                     "start_mechanism_event_id":int(previous["mechanism_event_id"]),
                                     "end_mechanism_event_id":mid,
                                     "start_frame":int(previous["frame"]),"end_frame":int(frame),
                                     "duration_ps":float(duration),"terminal_fate":fate,
                                     "start_fate":str(previous["fate"]),
                                     "n_internal_raw_jumps":int(previous["n_internal"]),
                                     **vec_fields("v",v),**vec_fields("a",a),
                                     **vec_fields("g",g),**vec_fields("s",s),
                                     "cross_within_A2":float(2*np.dot(v,a)),
                                     "cross_escape_A2":float(2*np.dot(v,g)),
                                     "cross_total_A2":float(2*np.dot(v,s)),
                                     "vector_closure_A":float(np.linalg.norm(s-a-g)),
                                     "cross_closure_A2":float(abs(2*np.dot(v,s)-2*np.dot(v,a)-2*np.dot(v,g)))}
                                records.append(rec); residence_count[w]+=1
                            current["n_internal"]=0
                            last_boundary[w]=current; intra[w].fill(0.0)
                        else:
                            intra[w]+=jv.dstr
                            if last_boundary[w] is not None:
                                last_boundary[w]["n_internal"]+=1
                else:
                    V[w]+=D.mic(O[old]-prevO[old],box)
            local+=1
        prevO,prevmask=O.copy(),mask.copy(); nframes=frame+1
        if progress and nframes%progress==0:
            print(f"{system}: frames={nframes:,} residences={len(records):,}",flush=True)

    sd=outdir/system; sd.mkdir(parents=True,exist_ok=True)
    rdf=pd.DataFrame(records)
    rdf.to_csv(sd/"PCR_residence_vectors.csv.gz",index=False,compression="gzip")
    maxv=float(rdf.vector_closure_A.max()) if len(rdf) else np.nan
    maxc=float(rdf.cross_closure_A2.max()) if len(rdf) else np.nan
    diag={"stage":STAGE,"version":VERSION,"system":system,"c_M":c_M,
          "n_frames":nframes,"n_complete_blocks":nframes//bframes,
          "n_raw_transfers":nraw,"n_stage4_events":len(s4),"n_pair_escapes":len(p2),
          "n_pair_escapes_seen":nesc_seen,"n_complete_residences":len(rdf),
          "n_boundary_sequences":n_boundary_sequences,
          "residence_count_closure":int(len(rdf)-(nesc_seen-n_boundary_sequences)),
          "n_identity_fallback_frames":nfallback,
          "identity_fallback_fraction":nfallback/max(nframes,1),
          "n_pairing_mismatch":nmismatch,"n_missing_physical_fingerprint":nmissing,
          "n_upstream_vs_block_walker_label_difference":nlabeldiff,
          "max_vector_closure_A":maxv,"max_cross_closure_A2":maxc,
          "computational_status":"PASS" if (nmismatch==0 and nmissing==0 and
          len(rdf)==nesc_seen-n_boundary_sequences and maxv<1e-10 and maxc<1e-10) else "FAIL"}
    pd.DataFrame([diag]).to_csv(sd/"PCR_diagnostics.csv",index=False)
    prov={"stage":STAGE,"version":VERSION,"system":system,
          "definitions_version":D.__version__,"trajectory":str(xyz),
          "stage4":str(s4p),"p2m":str(p2p),
          "sha256":{"stage4":sha256(s4p),"p2m":sha256(p2p),"config":sha256(config_path)},
          "boundary_convention":"immediately after escape; interval ends immediately after next escape",
          "identity_join":"unique physical fingerprint (frame,A_old_O,B_new_O)",
          "exact_identity":"s_m = a_m + g_m; cross_total = cross_within + cross_escape"}
    (sd/"provenance.json").write_text(json.dumps(prov,indent=2)+"\n")
    if diag["computational_status"]!="PASS": raise RuntimeError(diag)
    print(f"{system}: PASS | complete residences={len(rdf):,}")


def main():
    here=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--root",type=Path,default=PROJECT)
    p.add_argument("--trajectory-name",default="md_trajectory.xyz")
    p.add_argument("--stage4-dir",type=Path,default=PROJECT/"results/tables/stage4_relay/canonical")
    p.add_argument("--p2m-dir",type=Path,default=PROJECT/"results/pipeline2/P2_memory_mechanism/canonical")
    p.add_argument("--outdir",type=Path,default=PROJECT/"results/pipeline2/PCR_pair_cross/canonical")
    p.add_argument("--config",type=Path,default=here/"PCR_config.json")
    p.add_argument("--systems",nargs="+",default=D.SYSTEM_ORDER)
    p.add_argument("--max-frames",type=int); p.add_argument("--progress",type=int,default=200000)
    a=p.parse_args(); cfg=json.loads(a.config.read_text())
    if not np.isclose(float(cfg["complete_block_ps"]),float(D.BLOCK_PS)):
        raise RuntimeError("block duration differs from Stage0")
    for s in a.systems:
        analyse(s,a.root.resolve(),a.trajectory_name,a.stage4_dir.resolve(),a.p2m_dir.resolve(),
                a.outdir.resolve(),cfg,a.config.resolve(),a.max_frames,a.progress)


if __name__=="__main__": main()
