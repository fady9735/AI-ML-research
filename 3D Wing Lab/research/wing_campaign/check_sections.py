"""Frozen fresh 2D section checks and separate panel/transition sensitivity cases."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import json,time,hashlib,joblib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,replace
import numpy as np
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.analysis import WingSolver,Flight,_report
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.wing.validation import check_sections
from airfoil_ml.geometry import Airfoil
from airfoil_ml.xfoil import XFoilRunner,SolverSettings,Conditions
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'results/wing-campaign-20261011'

def solve(item):
 w=item['design'];wing=Wing(**{**w,'root_airfoil':Airfoil(**w['root_airfoil']),'tip_airfoil':Airfoil(**w['tip_airfoil'])});flight=Flight(alpha=4);s=WingSolver(wing,flight,24,16)
 with threadpool_limits(limits=1):
  try:r=_report(wing,flight,s.run(),s,ROOT/'results/model.joblib',0)
  finally:s.close()
  if not r['strips']:return {'id':item['id'],'status':'unsupported','warnings':r['warnings']}
  check=check_sections(r,ROOT/'results/model.joblib',ROOT/'.tools/Xfoil/bin/xfoil',ROOT/'data/wing-section-checks-campaign')
 return {'id':item['id'],'status':'checked',**check}

def main():
 manifest=json.loads((HERE/'dataset-manifest.json').read_text());items=[i for i in manifest['designs'] if i['split']=='independent'][:40];out=[];start=time.perf_counter()
 with ProcessPoolExecutor(max_workers=2) as p:
  for fut in as_completed([p.submit(solve,i) for i in items]):
   out.append(fut.result());(HERE/'section-checks.json').write_text(json.dumps(out,indent=2));print('Fresh section wings',len(out),'of',len(items),flush=True)
 checks=[c for r in out for c in r.get('checks',[])];ok=[c for c in checks if c['xfoil']['status']=='ok'];errors=np.array([[c['cl_difference_from_vlm_strip'],c['cd_difference_from_section_estimate']] for c in ok]);summary={'wings':40,'supported_wings':sum(r['status']=='checked' for r in out),'xfoil_calls':len(checks),'converged':len(ok),'failed':len(checks)-len(ok),'elapsed_seconds':time.perf_counter()-start,'matched_section_rmse':dict(zip(['CL','CD'],map(float,np.sqrt(np.mean(errors**2,axis=0))))),'not_whole_wing_validation':True}
 (HERE/'section-check-summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
 from airfoil_ml.model import feature_vector,_physical
 artifact=joblib.load(ROOT/'results/model.joblib');inputs=np.array([feature_vector(c['xfoil']) for c in ok]);truth=np.array([[c['xfoil'][k] for k in ['CL','CD','CM']] for c in ok])
 with threadpool_limits(limits=1):prediction=_physical(artifact['model'].predict(inputs))
 direct={'converged_rows':len(ok),'section_model_sha256':hashlib.sha256((ROOT/'results/model.joblib').read_bytes()).hexdigest(),'rmse':dict(zip(['CL','CD','CM'],np.sqrt(np.mean((prediction-truth)**2,axis=0)).tolist())),'mae':dict(zip(['CL','CD','CM'],np.mean(abs(prediction-truth),axis=0).tolist())),'not_used_for_retraining_or_selection':True}
 (HERE/'section-direct-model-check.json').write_text(json.dumps(direct,indent=2))
 sensitivity=[]
 for c in ok[:5]:
  ref=c['xfoil'];base=SolverSettings(**ref['request']['settings']);shape=Airfoil(ref['m'],ref['p'],ref['t']);cond=Conditions(ref['alpha'],ref['reynolds']);runs=[]
  for label,settings in [('reference_160_ncrit9',base),('panels_240',replace(base,panels=240)),('ncrit5',replace(base,ncrit=5))]:
   runner=XFoilRunner(ROOT/'.tools/Xfoil/bin/xfoil',run_dir=ROOT/'data/wing-section-sensitivity'/label,settings=settings);runs.append({'case':label,'result':runner.evaluate(shape,cond,force=True)})
  sensitivity.append({'reference':ref['key'],'runs':runs});(HERE/'section-sensitivity.json').write_text(json.dumps(sensitivity,indent=2));print('Sensitivity case',len(sensitivity),flush=True)
if __name__=='__main__':main()
