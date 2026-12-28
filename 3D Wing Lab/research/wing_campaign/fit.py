"""Validation-only model selection, frozen geometry splits, untouched final tests."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import json,hashlib,time,shutil,platform
from importlib.metadata import version
from pathlib import Path
from dataclasses import asdict
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error,r2_score
from threadpoolctl import threadpool_limits
from airfoil_ml.geometry import Airfoil
from airfoil_ml.wing.geometry import Wing
from airfoil_ml.wing.surrogate import engineered,vector,group_id,FEATURES,TARGETS,BOUNDS,physical
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'results/wing-campaign-20261011'

def metrics(y,p):
 return {key:{'rmse':float(np.sqrt(np.mean((y[:,i]-p[:,i])**2))),'mae':float(mean_absolute_error(y[:,i],p[:,i])),'r2':float(r2_score(y[:,i],p[:,i])),'nrmse':float(np.sqrt(np.mean((y[:,i]-p[:,i])**2))/max(np.std(y[:,i]),1e-12)),'p95_abs_error':float(np.percentile(abs(y[:,i]-p[:,i]),95)),'max_abs_error':float(np.max(abs(y[:,i]-p[:,i])))} for i,key in enumerate(TARGETS)}

def main():
 manifest=json.loads((HERE/'dataset-manifest.json').read_text())
 for name,expected in manifest['source_sha256'].items():
  if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('Solver source changed during the campaign; regenerate into a new campaign')
 data={k:[] for k in ('train','validation','test','independent')};failure=[];groups={k:set() for k in data};digest=hashlib.sha256();calls=0;elapsed=0
 for item in manifest['designs']:
  file=ROOT/'data/wing-training'/(item['id']+'.json')
  if not file.exists():raise RuntimeError(f'Campaign incomplete: missing {file.name}')
  content=file.read_bytes();digest.update(content);record=json.loads(content)
  if record['mesh']!=manifest['mesh'] or record['design']!=item['design'] or record['split']!=item['split']:raise RuntimeError('Dataset provenance mismatch')
  w=record['design'];wing=Wing(**{**w,'root_airfoil':Airfoil(**w['root_airfoil']),'tip_airfoil':Airfoil(**w['tip_airfoil'])});g=group_id(wing);split=record['split'];groups[split].add(g);calls+=record['solver_calls'];elapsed+=record['elapsed_seconds']
  for row in record['rows']:
   if row['status']!='success':failure.append(row);continue
   r=row['raw'];y=[r[k] for k in TARGETS]
   if not np.isfinite(y).all() or y[1]<-1e-9:failure.append({'status':'nonphysical','id':item['id'],'raw':r});continue
   y[1]=max(0,y[1]);data[split].append((vector(wing,r['alpha_deg']),y,g))
 for a in groups:
  for b in groups:
   if a!=b and groups[a]&groups[b]:raise RuntimeError('Mean-line geometry leakage between splits')
 arrays={s:(np.array([r[0] for r in rows]),np.array([r[1] for r in rows])) for s,rows in data.items()};x,y=arrays['train'];vx,vy=arrays['validation'];xx=engineered(x);vv=engineered(vx)
 start=time.perf_counter();candidates=[]
 with threadpool_limits(limits=1):
  for normalised in (False,True):
   ty=y.copy()
   if normalised:ty[:,1]*=np.pi*x[:,0];ty[:,2]/=x[:,0]
   for degree in (2,3,4):
    for reg in (1e-3,.1,10):
     model=make_pipeline(StandardScaler(),PolynomialFeatures(degree,include_bias=False),Ridge(alpha=reg));t=time.perf_counter();model.fit(xx,ty)
     p=model.predict(vv)
     if normalised:p[:,1]/=np.pi*vx[:,0];p[:,2]*=vx[:,0]
     p[:,1]=np.maximum(p[:,1],0)
     candidates.append({'name':f'polynomial-{degree}-ridge-{reg}-physics-{normalised}','model':model,'log_drag':False,'physics_normalised':normalised,'validation':metrics(vy,p),'seconds':time.perf_counter()-t});print(candidates[-1]['name'],candidates[-1]['validation'],flush=True)
  for seed in (41,42,43):
   model=ExtraTreesRegressor(n_estimators=400,min_samples_leaf=2,random_state=seed,n_jobs=1);t=time.perf_counter();model.fit(xx,y)
   candidates.append({'name':f'extra-trees-400-seed-{seed}','model':model,'log_drag':False,'validation':metrics(vy,model.predict(vv)),'seconds':time.perf_counter()-t});print(candidates[-1]['name'],candidates[-1]['validation'],flush=True)
  for seed in (41,42,43):
   model=MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=800,max_leaf_nodes=31,learning_rate=.05,l2_regularization=1,random_state=seed));ty=y.copy();ty[:,1]=np.log(np.maximum(y[:,1],1e-10));t=time.perf_counter();model.fit(xx,ty);p=model.predict(vv);p[:,1]=np.exp(p[:,1]);candidates.append({'name':f'hist-gradient-800-seed-{seed}','model':model,'log_drag':True,'validation':metrics(vy,p),'seconds':time.perf_counter()-t});print(candidates[-1]['name'],candidates[-1]['validation'],flush=True)
  # Choose one complete model using validation only. Tests below cannot alter this choice.
  limits=manifest['gate']['validation_nrmse_max'];eligible=[c for c in candidates if all(c['validation'][k]['nrmse']<=limits[k] for k in TARGETS)]
  chosen=min(eligible or candidates,key=lambda c:sum(c['validation'][k]['nrmse'] for k in TARGETS));artifact={'kind':'wing_surrogate','schema_version':1,'features':FEATURES,'targets':TARGETS,'bounds':BOUNDS.tolist(),'mesh':manifest['mesh'],'model':chosen['model'],'log_drag':chosen['log_drag'],'physics_normalised':chosen.get('physics_normalised',False)}
  learning=[];tg=np.array([row[2] for row in data['train']]);unique=np.unique(tg);rng_curve=np.random.default_rng(61016);ordered=rng_curve.permutation(unique)
  for fraction in (.25,.5,.75,1):
   mask=np.isin(tg,ordered[:max(1,int(len(ordered)*fraction))]);cur=clone(chosen['model']);cy=y[mask].copy()
   if chosen.get('log_drag'):cy[:,1]=np.log(np.maximum(cy[:,1],1e-10))
   if chosen.get('physics_normalised'):cy[:,1]*=np.pi*x[mask,0];cy[:,2]/=x[mask,0]
   cur.fit(xx[mask],cy);ca={**artifact,'model':cur};cp=physical(ca,vx);cp[:,1]=np.maximum(cp[:,1],0)
   learning.append({'training_geometries':int(len(ordered)*fraction),'training_rows':int(sum(mask)),'validation':metrics(vy,cp)})
  results={};inconsistent={}
  for split,(sx,sy) in arrays.items():
   p=physical(artifact,sx);inconsistent[split]={'negative_drag':int(sum(p[:,1]<0)),'refused_drag_below_minus_1e4':int(sum(p[:,1]<-1e-4))};p[:,1]=np.maximum(p[:,1],0);results[split]=metrics(sy,p)
   np.savez_compressed(HERE/(split+'-predictions.npz'),inputs=sx,truth=sy,predictions=p,groups=np.array([r[2] for r in data[split]]))
  # Bootstrap whole wings, not individual operating points.
  ix,iy=arrays['independent'];ip=physical(artifact,ix);ip[:,1]=np.maximum(ip[:,1],0);gi=np.array([r[2] for r in data['independent']]);ug=np.unique(gi);rng=np.random.default_rng(61015);boot=[]
  for _ in range(500):
   selected=rng.choice(ug,len(ug),replace=True);inds=np.concatenate([np.flatnonzero(gi==g) for g in selected]);boot.append(np.sqrt(np.mean((iy[inds]-ip[inds])**2,axis=0)))
  ci={k:np.percentile(np.array(boot)[:,i],[2.5,97.5]).tolist() for i,k in enumerate(TARGETS)}
  gate=manifest['gate']['validation_nrmse_max'];passed=all(results[s][k]['nrmse']<=gate[k] for s in ['validation','independent'] for k in TARGETS) and all(inconsistent[s]['refused_drag_below_minus_1e4']/len(data[s])<=.01 for s in ['validation','independent'])
  # Real elapsed batch time and one request time; no expensive solver included here.
  t=time.perf_counter()
  for _ in range(10):physical(artifact,ix)
  batch=(time.perf_counter()-t)/10
  t=time.perf_counter()
  for _ in range(50):physical(artifact,ix[:1])
  single=(time.perf_counter()-t)/50
 report={'selected':chosen['name'],'learning_curve':learning,'selection':'minimum sum of validation nRMSE among candidates meeting validation limits when available; no final-test selection','counts':{s:len(rows) for s,rows in data.items()},'geometries':{s:len(g) for s,g in groups.items()},'real_solver_calls':calls,'failed_or_nonphysical_rows':len(failure),'worker_seconds_sum':elapsed,'training_seconds':time.perf_counter()-start,'dataset_sha256':digest.hexdigest(),'metrics':results,'independent_rmse_95pct_geometry_bootstrap':ci,'nonphysical_predictions':inconsistent,'drag_floor':'negative CD predictions down to -0.0001 floored at zero; larger violations refused','gate':{'passed':passed,'nrmse_limits':gate},'prediction_timing':{'batch_rows':len(ix),'batch_seconds':batch,'single_seconds':single},'candidates':[{k:v for k,v in c.items() if k!='model'} for c in candidates],'limitations':['Numerical surrogate fidelity, not experimental validation.','Training mesh 24 half-span × 16 chord; residual discretisation error remains.','Extreme low-aspect-ratio/high-camber cases are excluded from the training envelope.','Only CL, induced CD and inviscid CM; section ML remains separate.'],'runtime':{'python':platform.python_version(),**{name:version(name) for name in ['numpy','scipy','scikit-learn','joblib','openaerostruct','openmdao']}},'source_manifest':'dataset-manifest.json'}
 artifact['metrics']=results;artifact['dataset_sha256']=digest.hexdigest();artifact['selected']=chosen['name'];artifact['report']=report
 out=HERE/'candidate-model.joblib';joblib.dump(artifact,out);(HERE/'training-report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 print('Selected',chosen['name'],'gate',passed,'independent',results['independent'],flush=True)
 if passed:
  for folder in (ROOT/'results/wing-model',ROOT/'site-data/results/wing-model'):
   folder.mkdir(exist_ok=True,parents=True);temp=folder/'.model.joblib.tmp';shutil.copy2(out,temp);temp.replace(folder/'model.joblib');temp=folder/'.metrics.json.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(folder/'metrics.json')
 else:print('Candidate retained for research only; model not deployed.',flush=True)
if __name__=='__main__':main()
