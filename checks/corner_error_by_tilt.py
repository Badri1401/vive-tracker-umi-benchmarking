"""corner errors of find_markers against the truth, by tilt; and pose from true corners + noise"""
import sys; B=str(__import__('pathlib').Path(__file__).resolve().parents[1])
sys.path[:0]=[B,B+'/tests']
import numpy as np, cv2; cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation as Ro
import test_cube_pose as t
from vb import geom, cube_pose as cp
from vb.rig import load_rig
rig=load_rig(B+'/rig.json'); blur=float(sys.argv[1]); s=int(sys.argv[2]); rng=np.random.default_rng(s)
F=np.array([[1,0,0],[0,0,-1],[0,1,0]],float); K=t.K
E=[]; P={'found':[],'true+0.1px':[]}
for k in range(50):
    hand=('right','left')[k%2]; z=rng.uniform(.3,.65); a=rng.uniform(-30,30,3)
    T=geom.make(Ro.from_euler('xyz',a,degrees=True).as_matrix()@F,[rng.uniform(-.2,.2)*z,rng.uniform(-.15,.15)*z,z])
    f=t.both_eyes(rig,hand,T,blur=blur,seed=10*k+7*s); fake=[]
    for e,(Te,fo) in enumerate(zip((T,t.T_C1_C0@T),f)):
        c2={}
        for i,c in fo.corners.items():
            if i not in rig.ids(hand): continue
            M=Te@rig.T_Q_M(hand,i); X=cp.marker_corners(rig.side_m(i))@M[:3,:3].T+M[:3,3]; u=X@K.T; u=u[:,:2]/u[:,2:]
            tilt=np.degrees(np.arccos(min(1,abs(M[:3,2]@M[:3,3])/np.linalg.norm(M[:3,3])))); d=c-u; out=u-u.mean(0)
            # raw corners too
            r=fo.raw[i] if i in fo.raw else c*np.nan; r=np.asarray(r).reshape(4,2)
            # part along the short axis (foreshortened) and the long axis of the marker in the picture
            w,V=np.linalg.eigh(out.T@out); sh,lo=V[:,0],V[:,1]
            size=lambda q,ax:(np.abs((q-q.mean(0))@ax)).mean()
            E.append((tilt,fo.how[i],*d.mean(0),size(c,sh)-size(u,sh),size(c,lo)-size(u,lo),size(r,sh)-size(u,sh),size(r,lo)-size(u,lo),np.sqrt((d**2).sum(1).mean()),size(u,sh)))
            c2[i]=u+rng.normal(0,.1,u.shape)
        fake.append(cp.Found(corners=c2,how={i:'own' for i in c2}))
    for nm,ff in (('found',f),('true+0.1px',fake)):
        r=t.solve_cube(rig,t.STEREO,hand,*ff)
        if r.T_C_Q is not None: d,g=geom.pose_error(T,r.T_C_Q); P[nm].append((r.n_markers,1e3*d,np.degrees(g)))
print(f'blur {blur} seed {s}')
for lo,hi in ((0,25),(25,45),(45,60),(60,70),(70,80)):
    x=[q for q in E if lo<=q[0]<hi]
    if x:
        y=np.array([q[2:] for q in x]); own=sum(q[1]=='own' for q in x)
        print(f'  tilt {lo}-{hi}: n {len(x)} own {own} | centre dx {np.median(y[:,0]):+.2f} dy {np.median(y[:,1]):+.2f} | half size short {np.median(y[:,2]):+.2f} long {np.median(y[:,3]):+.2f} (raw {np.median(y[:,4]):+.2f} {np.median(y[:,5]):+.2f}) | corner rms {np.median(y[:,6]):.2f} px | half short side {np.median(y[:,7]):.1f} px')
for nm,p in P.items():
    p=np.array(p); print('  pose from',nm,' '.join(f'{n} markers: {np.median(p[p[:,0]==n,1]):.2f} mm {np.median(p[p[:,0]==n,2]):.2f} deg (n {int((p[:,0]==n).sum())})' for n in (1,2,3) if (p[:,0]==n).any()))
