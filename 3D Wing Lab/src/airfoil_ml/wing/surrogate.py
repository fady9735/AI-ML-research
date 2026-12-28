"""Dedicated, dimensionless wing surrogate; never a replacement for viscous analysis."""
from functools import lru_cache
from io import BytesIO
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from .geometry import Wing

FEATURES=['aspect_ratio','taper','sweep_deg','dihedral_deg','tip_twist_deg','root_camber','root_camber_position','tip_camber','tip_camber_position','alpha_deg']
TARGETS=['CL','CD_induced','CM_pitch_inviscid']
BOUNDS=np.array([[8,30],[.3,1],[0,15],[0,6],[-4,2],[0,.04],[.2,.7],[0,.04],[.2,.7],[-2,10]],dtype=float)

def vector(wing,alpha):
    return np.array([wing.aspect_ratio,wing.tip_chord/wing.root_chord,wing.sweep,wing.dihedral,wing.tip_twist,
                     wing.root_airfoil.m,wing.root_airfoil.p,wing.tip_airfoil.m,wing.tip_airfoil.p,float(alpha)])

def group_id(wing):
    """Scale/thickness variants belong to one inviscid mean-line geometry group."""
    return hashlib.sha256(json.dumps(np.round(vector(wing,0)[:-1],10).tolist()).encode()).hexdigest()[:20]

def engineered(x):
    """Thin-airfoil camber integrals smooth the NACA camber-position dependence.

    They are features only: all fitted labels come from actual 3D VLM solves.
    Root/tip zero-lift incidence and quarter-chord moment, in radians and [-].
    """
    x=np.atleast_2d(np.asarray(x,dtype=float));theta=np.linspace(0,np.pi,129);xx=(1-np.cos(theta))/2
    def camber(m,p):
        slope=np.where(xx[None,:]<p[:,None],2*m[:,None]/p[:,None]**2*(p[:,None]-xx),
                       2*m[:,None]/(1-p[:,None])**2*(p[:,None]-xx))
        a0=np.trapezoid(slope*(1-np.cos(theta)),theta,axis=1)/np.pi
        cm=.5*np.trapezoid(slope*(np.cos(2*theta)-np.cos(theta)),theta,axis=1)
        return a0,cm
    r0,rm=camber(x[:,5],x[:,6]);t0,tm=camber(x[:,7],x[:,8])
    return np.column_stack([1/(x[:,0]+2),x[:,1],np.deg2rad(x[:,2]),np.deg2rad(x[:,3]),
                            np.deg2rad(x[:,4]),r0,t0,rm,tm,np.deg2rad(x[:,9])])

@lru_cache(maxsize=2)
def _load(path,mtime,size):
    content=Path(path).read_bytes()
    a=joblib.load(BytesIO(content))
    if a.get('kind')!='wing_surrogate' or a.get('features')!=FEATURES or a.get('targets')!=TARGETS:
        raise ValueError('This is not a compatible dedicated wing model')
    if not a.get('report',{}).get('gate',{}).get('passed'):
        raise ValueError('This wing-model artifact has not passed its numerical-fidelity gates')
    bounds=np.asarray(a.get('bounds'),dtype=float)
    if bounds.shape!=(len(FEATURES),2) or not np.isfinite(bounds).all():
        raise ValueError('Wing-model training bounds are invalid')
    return a,hashlib.sha256(content).hexdigest()

def load(path):
    p=Path(path).resolve()
    if not p.is_file():raise ValueError('Train the dedicated wing model first')
    return _load(str(p),p.stat().st_mtime_ns,p.stat().st_size)

def physical(artifact,x):
    values=np.asarray(artifact['model'].predict(engineered(x)),dtype=float)
    if artifact.get('log_drag'):values[:,1]=np.exp(values[:,1])
    if artifact.get('physics_normalised'):
        ar=np.atleast_2d(x)[:,0]
        values[:,1]/=np.pi*ar
        values[:,2]*=ar
    return values

def predict(wing,alpha,path):
    a,digest=load(path);x=vector(wing,alpha)
    bounds=np.asarray(a['bounds'])
    if not np.isfinite(x).all():
        raise ValueError('Wing model inputs must be finite')
    outside=(x<bounds[:,0]-1e-10)|(x>bounds[:,1]+1e-10)
    if outside.any():
        names=[f'{FEATURES[i]}={x[i]:.3g} (allowed {bounds[i,0]:g}–{bounds[i,1]:g})'
               for i in np.flatnonzero(outside)]
        raise ValueError('Outside the wing-model envelope: '+', '.join(names)+'. Use Analyse wing.')
    values=physical(a,x[None,:])[0]
    if not np.isfinite(values).all() or values[1]<-1e-4:
        raise ValueError('Wing estimate is physically inconsistent; use the wing solver')
    floored=bool(values[1]<0)
    values[1]=max(0,values[1])
    return {'kind':'wing_surrogate_prediction','coefficients':dict(zip(TARGETS,map(float,values))),
            'model_sha256':digest,'training_mesh':a['mesh'],'validation':a['metrics']['independent'],
            'solver_verified':False,'nonnegative_drag_floor_applied':floored,'limitations':[
                'Estimates of attached-flow, incompressible, isolated rigid-wing VLM coefficients only.',
                'No total/profile drag, stall, complete-aircraft performance or structural validation.',
                'Thickness and absolute scale are excluded from this inviscid model; viscous drag still depends on them.',
                'Re-evaluate promising designs with the solver and refine the mesh before relying on gains.']}
