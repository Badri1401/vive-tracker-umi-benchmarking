import json,sys,itertools
from pathlib import Path
import numpy as np
TOOLS=Path(__file__).resolve().parent
PROJECT=TOOLS.parent.parent
sys.path.insert(0,str(PROJECT))
from vb import geom, rig as R
import cube_layout
from scipy.spatial.transform import Rotation as Ro
rg=R.load_rig(PROJECT/'rig.json'); sol=json.loads((TOOLS/'view_solution.json').read_text()); s=sol['markers']
hands=('right','left'); ids={h:[str(i) for i in rg.ids(h)] for h in hands}
M={i:np.array(s[i]['T_Tr_M']) for i in s}; C={i:np.array(s[i]['T_Tr_M_cad']) for i in s}
mid={}
for h in hands:
    n=np.array([M[i][:3,2] for i in ids[h]]); c=np.array([M[i][:3,3] for i in ids[h]])
    w=np.array([min(s[i]['sightings'],500) for i in ids[h]],float)
    est=c-0.0226*n; m=np.average(est,0,w); mid[h]=m
    print(h,'cube middle in tracker (mm)',(m*1000).round(1),'| each marker off the common middle (mm)',{i:round(float(np.linalg.norm(e-m))*1000,1) for i,e in zip(ids[h],est)})
    print('   angles between normals (deg):',{f'{a}-{b}':int(round(np.degrees(np.arccos(np.clip(M[a][:3,2]@M[b][:3,2],-1,1))))) for a,b in itertools.combinations(ids[h],2)})
cad_mid={h:(geom.inv(rg.T_B_G_cad(h))@rg.T_B_Q)[:3,3] for h in hands}
best=[]
perms=list(itertools.permutations(range(5)))
W={i:min(s[i]['sightings'],500)**0.5 for i in s}
A={h:np.array([C[i][:3,2] for i in ids[h]]) for h in hands}
B={h:np.array([M[i][:3,2]*W[i] for i in ids[h]]) for h in hands}
# middles fix the rotation up to the noise: B = X @ A, plus the shared translation
P=np.array([cad_mid[h] for h in hands]); Q=np.array([mid[h] for h in hands])
top={}
for h in hands:
    scored=[]
    for p in perms:
        H=B[h].T@A[h][list(p)]; U,S,Vt=np.linalg.svd(H); d=np.sign(np.linalg.det(U@Vt)); Rm=U@np.diag([1,1,d])@Vt
        err=sum(W[i]**2*(1-float(M[i][:3,2]@Rm@A[h][p[k]])) for k,i in enumerate(ids[h]))
        scored.append((err,p,Rm))
    scored.sort(key=lambda x:x[0]); top[h]=scored[:60]
out=[]
for er,pr,Rr in top['right']:
    for el,pl,Rl in top['left']:
        # one rotation X for both trackers
        H=sum(B[h].T@A[h][list(p)] for h,p in (('right',pr),('left',pl))); U,S,Vt=np.linalg.svd(H); Rm=U@np.diag([1,1,np.sign(np.linalg.det(U@Vt))])@Vt
        ang=[np.degrees(np.arccos(np.clip(M[i][:3,2]@Rm@A[h][p[k]],-1,1))) for h,p in (('right',pr),('left',pl)) for k,i in enumerate(ids[h])]
        t=np.mean(Q-P@Rm.T,0); res=np.linalg.norm(Q-(P@Rm.T+t),axis=1)
        big=[a for a,i in zip(ang,ids['right']+ids['left']) if s[i]['sightings']>=100]
        out.append((np.mean(np.square(big))+np.sum((res*1000)**2)+0.1*np.linalg.norm(t*1000),np.max(big),res*1000,t*1000,Rm,pr,pl,ang))
out.sort(key=lambda x:x[0])

o=out[0]; Rm=o[4]
faces={h:[rg.face(int(i)) for i in ids[h]] for h in hands}
on={i:faces[h][p[k]] for h,p in (('right',o[5]),('left',o[6])) for k,i in enumerate(ids[h])}
face_id={(h,rg.face(int(i))):int(i) for h in hands for i in ids[h]}
# the offset: from all marker centres, each on the face found
def cad_on(i): return geom.inv(rg.T_B_G_cad(s[i]['hand']))@rg.T_B_Q@rg.T_Q_M(s[i]['hand'],face_id[s[i]['hand'],on[i]])
big=[i for i in s if s[i]['sightings']>=100]
X=cube_layout.rigid(np.array([cad_on(i)[:3,3] for i in big]),np.array([M[i][:3,3] for i in big]))
print('offset libsurvive<-CAD: turn',Ro.from_matrix(X[:3,:3]).as_rotvec(degrees=True).round(1),'deg, shift',(X[:3,3]*1000).round(1),'mm')
for i in sorted(s,key=int):
    E=geom.inv(X@cad_on(i))@M[i]
    roll=float(np.degrees(np.arctan2(E[1,0]-E[0,1],E[0,0]+E[1,1])))
    off=float(1000*np.linalg.norm((X@cad_on(i))[:3,3]-M[i][:3,3]))
    s[i].update(on_face=on[i],roll_deg=round(roll),off_on_face_mm=round(off,1))
    print(' %-5s %s design %-10s is on %-10s turned %4.0f deg, %.1f mm off, n=%d'%(s[i]['hand'],i,s[i]['face'],on[i],roll,off,s[i]['sightings']))
sol['X']=X.tolist()
(TOOLS/'view_solution.json').write_text(json.dumps(sol,indent=1))
