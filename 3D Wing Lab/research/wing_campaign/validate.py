"""Independent implementation and two-axis mesh verification; no experimental claims."""
import json,time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.wing.analysis import WingSolver,Flight
from airfoil_ml.geometry import Airfoil
from independent_pilot import independent
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'results/wing-campaign-20261011'
cases={
 'flat_ar10':Wing(span=2.4,root_chord=.24,tip_chord=.24,sweep=0,dihedral=0,tip_twist=0,root_airfoil=Airfoil(0,.4,.12),tip_airfoil=Airfoil(0,.4,.12)),
 'default':Wing(),
 'low_ar_swept':Wing(span=.9,root_chord=.4,tip_chord=.16,sweep=20,dihedral=10,tip_twist=-6,root_airfoil=Airfoil(.06,.2,.18),tip_airfoil=Airfoil(.04,.7,.08)),
 'high_ar':Wing(span=6,root_chord=.3,tip_chord=.12,sweep=0,dihedral=0,tip_twist=-3,root_airfoil=Airfoil(.04,.4,.12),tip_airfoil=Airfoil(.02,.4,.10)),
 'positive_twist':Wing(span=3,root_chord=.3,tip_chord=.10,sweep=15,dihedral=6,tip_twist=4,root_airfoil=Airfoil(.01,.7,.12),tip_airfoil=Airfoil(.06,.2,.12)),
 'aft_camber':Wing(span=2.4,root_chord=.3,tip_chord=.18,sweep=10,dihedral=0,tip_twist=0,root_airfoil=Airfoil(.06,.7,.12),tip_airfoil=Airfoil(.06,.7,.12)),
}
rows=[]
with threadpool_limits(limits=1):
 for name,w in cases.items():
  for ns,nc in [(24,8),(24,16),(48,16),(24,32)]:
   t=time.perf_counter();s=WingSolver(w,Flight(alpha=4),ns,nc)
   try: raw=s.run()
   finally:s.close()
   row={'case':name,'design':asdict(w),'span':ns,'chord':nc,'seconds':time.perf_counter()-t,'oas':{k:raw[k] for k in ['CL','CD_induced','CM_pitch_inviscid']}}
   if(ns,nc)==(24,16):row['aerosandbox']=independent(w,4,ns,nc,raw)
   rows.append(row);(HERE/'validation.json').write_text(json.dumps(rows,indent=2));print(name,ns,nc,row['oas'],flush=True)
