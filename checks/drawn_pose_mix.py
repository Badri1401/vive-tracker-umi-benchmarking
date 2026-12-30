"""vb solve_cube on drawn cubes: angle error by pose kind. usage: pose_mix.py <blur> <seed>"""
import sys; B=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path[:0]=[B,B+'/tests']
import numpy as np, cv2; cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation as Ro
import test_cube_pose as t
from vb import geom
from vb.rig import load_rig
rig=load_rig(B+'/rig.json'); blur=float(sys.argv[1]); s=int(sys.argv[2]); rng=np.random.default_rng(s)
F=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)
def corner(r):   # back face about 32 deg off, as in the red test
    return t.view_of
rows=[]
for k in range(60):
    hand=('right','left')[k%2]; z=rng.uniform(.3,.65); a=rng.uniform(-30,30,3)
    T=geom.make(Ro.from_euler('xyz',a,degrees=True).as_matrix()@F,[rng.uniform(-.2,.2)*z,rng.uniform(-.15,.15)*z,z])
    r=t.solve_cube(rig,t.STEREO,hand,*t.both_eyes(rig,hand,T,blur=blur,seed=10*k+7*s))
    if r.T_C_Q is None: rows.append((r.status,0,np.nan,np.nan)); continue
    d,g=geom.pose_error(T,r.T_C_Q); rows.append((r.status,r.n_markers,1e3*d,np.degrees(g)))
for n in (1,2,3):
    x=np.array([(q[2],q[3]) for q in rows if q[1]==n]).reshape(-1,2)
    if len(x): print(f'blur {blur} seed {s} markers {n}: n {len(x)} median {np.median(x[:,0]):.2f} mm {np.median(x[:,1]):.2f} deg, 9 of 10 {np.percentile(x[:,0],90):.2f} mm {np.percentile(x[:,1],90):.2f} deg')
x=np.array([(q[2],q[3]) for q in rows if q[0]=='ok']); print(f'blur {blur} seed {s} status ok: n {len(x)} of {len(rows)} median {np.median(x[:,0]):.2f} mm {np.median(x[:,1]):.2f} deg')
