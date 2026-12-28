"""Frozen geometry-grouped, resumable OAS campaign. Every row is a real solver call."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['OPENMDAO_REPORTS']='0'
import argparse,json,time,hashlib,platform,fcntl
from pathlib import Path
from dataclasses import asdict
import numpy as np
from scipy.stats import qmc
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.wing.analysis import WingSolver,Flight
from airfoil_ml.geometry import Airfoil
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'results/wing-campaign-20261011';DATA=ROOT/'data/wing-training'
BOUNDS=[[8,30],[.3,1],[0,15],[0,6],[-4,2],[0,.04],[.2,.7],[0,.04],[.2,.7]]
def create():
 rows=[]
 for cohort,count,seed in [('development',1200,61011),('independent',100,61012)]:
  samples=qmc.scale(qmc.LatinHypercube(d=9,seed=seed).random(count),np.array(BOUNDS)[:,0],np.array(BOUNDS)[:,1]);rng=np.random.default_rng(seed+10)
  indices=rng.permutation(count)
  for i,z in enumerate(samples):
   ar,taper,sweep,dih,twist,mr,pr,mt,pt=map(float,z)
   if i%12==0:mr=mt=0;pr=pt=.4
   elif i%12==1:mt=mr;pt=pr
   wing=Wing(span=ar*.32*(1+taper)/2,root_chord=.32,tip_chord=.32*taper,sweep=sweep,dihedral=dih,tip_twist=twist,root_airfoil=Airfoil(mr,pr,.12),tip_airfoil=Airfoil(mt,pt,.12))
   # IDs omit scale and thickness: those do not alter this incompressible mean-line VLM.
   ident=hashlib.sha256(json.dumps([ar,taper,sweep,dih,twist,mr,pr,mt,pt]).encode()).hexdigest()[:20]
   rank=int(np.where(indices==i)[0][0]);split='independent' if cohort=='independent' else ('train' if rank<840 else 'validation' if rank<1020 else 'test')
   alphas=([float(x) for x in rng.uniform(-2,10,7)] if cohort=='independent' else [-2,0,2,4,6,8,10])
   rows.append({'id':ident,'split':split,'design':asdict(wing),'alphas':alphas})
 manifest={'schema_version':1,'seed':61011,'mesh':{'half_span_panels':24,'chord_panels':16},'bounds':BOUNDS,'designs':rows,'solver':'OpenAeroStruct 2.12.0 / OpenMDAO 3.45.1 incompressible VLM','targets':['CL','CD_induced','CM_pitch_inviscid'],'gate':{'validation_nrmse_max':{'CL':.05,'CD_induced':.10,'CM_pitch_inviscid':.05},'independent_nrmse_same_limits':True},'physical_validation':False,'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/airfoil_ml/wing/analysis.py',ROOT/'src/airfoil_ml/wing/geometry.py']},'python':platform.python_version()}
 (HERE/'dataset-manifest.json').write_text(json.dumps(manifest,indent=2));return manifest

def solve(item):
 start=time.perf_counter();w=item['design'];wing=Wing(**{**w,'root_airfoil':Airfoil(**w['root_airfoil']),'tip_airfoil':Airfoil(**w['tip_airfoil'])});s=None;rows=[]
 with threadpool_limits(limits=1):
  try:
   s=WingSolver(wing,Flight(),24,16)
   for alpha in item['alphas']:
    try:rows.append({'status':'success','raw':s.run(alpha)})
    except Exception as e:rows.append({'status':'failure','alpha_deg':alpha,'error':f'{type(e).__name__}: {e}'})
  except Exception as e:rows=[{'status':'failure','alpha_deg':a,'error':f'{type(e).__name__}: {e}'} for a in item['alphas']]
  finally:
   if s is not None:s.close()
 return {**item,'rows':rows,'elapsed_seconds':time.perf_counter()-start,'mesh':{'half_span_panels':24,'chord_panels':16},'solver_calls':s.calls if s is not None else 0}

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--limit',type=int);args=p.parse_args();DATA.mkdir(exist_ok=True,parents=True)
 lock=(HERE/'generation.lock').open('a')
 try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise RuntimeError('Another wing campaign generator is already running')
 manifest=json.loads((HERE/'dataset-manifest.json').read_text()) if (HERE/'dataset-manifest.json').exists() else create()
 for name,expected in manifest['source_sha256'].items():
  if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('Solver source changed; use a new campaign instead of mixing labels')
 todo=[w for w in manifest['designs'] if not(DATA/(w['id']+'.json')).exists()];todo=todo[:args.limit] if args.limit else todo
 start=time.perf_counter();done=0
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  pending=[pool.submit(solve,w) for w in todo]
  for future in as_completed(pending):
   result=future.result();target=DATA/(result['id']+'.json');temp=target.with_suffix('.tmp');temp.write_text(json.dumps(result,allow_nan=False));temp.replace(target);done+=1
   if done%10==0 or done==len(todo):
    progress={'new_geometries':done,'remaining':len(todo)-done,'elapsed_seconds':time.perf_counter()-start,'workers':args.workers,'all_saved_geometries':len(list(DATA.glob('*.json')))}
    (HERE/'generation-progress.json').write_text(json.dumps(progress,indent=2));print(progress,flush=True)
if __name__=='__main__':main()
