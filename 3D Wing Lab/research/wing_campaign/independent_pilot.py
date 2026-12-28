import json,time
from dataclasses import replace
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import aerosandbox as asb
from airfoil_ml.wing.geometry import Wing,solver_mesh
from airfoil_ml.wing.analysis import WingSolver,Flight
from airfoil_ml.geometry import Airfoil
class ExactMeshWing(asb.Wing):
 def mesh_thin_surface(self,**kwargs):return self.points,self.faces

def independent(w,alpha,ns,nc,raw):
 left=solver_mesh(w,ns,nc)
 right=left[:,:-1,:][:,::-1,:].copy();right[:,:,1]*=-1
 mesh=np.concatenate([left,right],axis=1);nx,ny=mesh.shape[:2]
 faces=np.array([[i*ny+j,(i+1)*ny+j,(i+1)*ny+j+1,i*ny+j+1] for j in range(ny-1) for i in range(nx-1)])
 ew=ExactMeshWing(xsecs=[asb.WingXSec(),asb.WingXSec(xyz_le=[0,1,0])]);ew.points=mesh.reshape(-1,3);ew.faces=faces
 chords=np.asarray(raw['chords_m']);width=np.asarray(raw['strip_widths_m']);mac=2*np.sum(((chords[1:]+chords[:-1])/2)**2*width)/raw['solver_area_m2']
 plane=asb.Airplane(wings=[ew],s_ref=raw['solver_area_m2'],c_ref=mac,b_ref=w.span,xyz_ref=[.25*w.root_chord,0,0])
 vlm=asb.VortexLatticeMethod(plane,asb.OperatingPoint(velocity=34.03,alpha=alpha),spanwise_resolution=1,chordwise_resolution=nc,align_trailing_vortices_with_wind=True)
 r=vlm.run();return {k:float(r[s]) for k,s in [('CL','CL'),('CD_induced','CD'),('CM_pitch_inviscid','Cm')]}
if __name__ == '__main__':
 rows=[]
 with threadpool_limits(limits=1):
  for name,w in [('flat',Wing(sweep=0,dihedral=0,tip_twist=0,root_airfoil=Airfoil(0,.4,.12),tip_airfoil=Airfoil(0,.4,.12))),('default',Wing())]:
   s=WingSolver(w,Flight(),16,8)
   try:r=s.run()
   finally:s.close()
   a=independent(w,4,16,8,r);o={k:r[k] for k in a}
   rows.append({'case':name,'oas':o,'asb':a});print(rows[-1],flush=True)
 Path(__file__).resolve().parents[2]/'results/wing-campaign-20261011/independent-pilot.json'.write_text(json.dumps(rows,indent=2))
