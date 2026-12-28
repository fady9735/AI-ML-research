"""Fresh random geometry checks, including a finer mesh; no use in model selection."""
import json,time
from pathlib import Path
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.analysis import WingSolver,Flight
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.geometry import Airfoil
from independent_pilot import independent
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'results/wing-campaign-20261011'
items=[i for i in json.loads((HERE/'dataset-manifest.json').read_text())['designs'] if i['split']=='independent'][:20];out=[]
with threadpool_limits(limits=1):
 for item in items:
  d=item['design'];w=Wing(**{**d,'root_airfoil':Airfoil(**d['root_airfoil']),'tip_airfoil':Airfoil(**d['tip_airfoil'])});alpha=4;r={'id':item['id'],'alpha':alpha,'design':d}
  for ns,nc,label in [(24,16,'training_mesh'),(48,16,'span_refined'),(24,32,'chord_refined')]:
   s=WingSolver(w,Flight(alpha),ns,nc);t=time.perf_counter()
   try:raw=s.run()
   finally:s.close()
   r[label]={k:raw[k] for k in ['CL','CD_induced','CM_pitch_inviscid']};r[label]['seconds']=time.perf_counter()-t
   if label=='training_mesh':r['independent_solver']=independent(w,alpha,ns,nc,raw)
  out.append(r);(HERE/'random-validation.json').write_text(json.dumps(out,indent=2));print('Independent numerical wing checks',len(out),'of',len(items),flush=True)
