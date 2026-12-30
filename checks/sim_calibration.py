"""Made-up data for PLAN.md steps 4 and 7: how well can cube and Vive agree, which limits can a good set-up pass, and which errors stay hidden?
Run one part:  python sim_calibration.py limits [stand2|stand4|head2|head4]|hidden|turning|ruler|distance     Lengths in mm.
Vive noise = the still RMSE of Sensors 2023, 23(2), 725, "mean in all directions". The study gives it PER AXIS, so it is put on every axis.
Not in here: movement, sticker errors, time errors, Vive errors that are constant over the room. Real results will be worse."""
import json,sys,numpy as np,cv2
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
cv2.setNumThreads(2); rng=np.random.default_rng(3); U=Path(__file__).resolve().parents[2]
VIVE={'2 stations':(.435,.460),'4 stations':(.171,.220)}                                                          # mm, deg, per axis
def T(r,t): M=np.eye(4); M[:3,:3]=r; M[:3,3]=t; return M
def inv(M): r=M[:3,:3].T; return T(r,-r@M[:3,3])
def J(d): return T(R.from_quat(d['quaternion']).as_matrix(),d['position'])
FB=json.load(open(U/'V11_FINAL/description/frames_V11.json'))['frames_in_base']; V=json.load(open(U/'VIVE_MOUNT/description/frames_vive.json'))['V11']['right_gripper']
T_B_Q=J(FB['cube']); T_Q_B=inv(T_B_Q); T_G_Q=inv(J(V['tracker_in_cube'])); FACES=[T_Q_B@J(FB[k]) for k in('cube_back','cube_top','cube_right','cube_left','cube_under')]
K=np.array([[651.6,0,940.7],[0,651.1,585.8],[0,0,1.]]); D=np.array([.0459,-.02526,-.000685,.00278,0]); SQ=np.array([[-19,19,0],[19,19,0],[19,-19,0],[-19,-19,0.]])
_n=FACES[0][:3,2]+FACES[1][:3,2]; _n/=np.linalg.norm(_n); _v=np.cross(_n,[0,0,-1.]); FACING=R.from_rotvec(_v/np.linalg.norm(_v)*np.arccos(-_n[2]))   # back and top look at the camera
T_H_C=T(R.from_euler('xyz',[100,5,-3],degrees=True).as_matrix(),[20,-60,40.]); T_W_C=T(R.from_euler('xyz',[-125,0,0],degrees=True).as_matrix(),[0,0,1500.])
BASE=np.array([-60.6,0,0.])                                                                                       # T_C1_C0, mm
def two_eyes(P,r,t,K0,K1,turn=(0,0,0)):
    """corners in both eyes; turn = how the right lens is really turned against its file, deg"""
    X=P@cv2.Rodrigues(r)[0].T+t; return cv2.projectPoints(X,np.zeros(3),np.zeros(3),K0,D)[0][:,0],cv2.projectPoints(X,np.radians(np.array(turn,float)),BASE,K1,D)[0][:,0]
def read_cube(T_C_Q,px=.2,size=1.,Ktrue=K,turn=(0,0,0),full=False):
    """what the camera would report, both eyes. size = real marker / assumed marker, Ktrue and turn = the real lenses (the reader always uses K and no turn). None if fewer than 2 markers"""
    P=[];p=[];q=[]; r0=cv2.Rodrigues(T_C_Q[:3,:3])[0].ravel(); t0=T_C_Q[:3,3]
    for M in FACES:
        A=T_C_Q@M
        if -A[:3,2]@A[:3,3]/np.linalg.norm(A[:3,3])<.25: continue
        X=SQ@M[:3,:3].T; a,b=two_eyes(X*size+M[:3,3],r0,t0,Ktrue,Ktrue,turn)
        if any((e<20).any() or (e[:,0]>1900).any() or (e[:,1]>1180).any() for e in(a,b)): continue
        P.append(X+M[:3,3]); p.append(a+rng.normal(0,px,a.shape)); q.append(b+rng.normal(0,px,b.shape))
    if len(P)<2: return None
    P,p,q=map(np.concatenate,(P,p,q)); _,r,t=cv2.solvePnP(P,p,K,D,flags=cv2.SOLVEPNP_SQPNP); L=T(cv2.Rodrigues(r)[0],t.ravel())
    f=lambda x:np.concatenate([(u-v).ravel() for u,v in zip(two_eyes(P,x[:3],x[3:]*100,K,K),(p,q))]); o=least_squares(f,np.r_[r.ravel(),t.ravel()/100],method='lm'); M=T(cv2.Rodrigues(o.x[:3])[0],o.x[3:]*100)
    if not full: return M
    r,t=cv2.solvePnPRefineLM(P,p,K,D,r,t); zl=(P@cv2.Rodrigues(r)[0].T+t.ravel())[:,2]; u=cv2.undistortPoints(p[:,None],K,D)[:,0]; w=cv2.undistortPoints(q[:,None],K,D)[:,0]
    H=cv2.triangulatePoints(np.eye(3,4),np.c_[np.eye(3),BASE],u.T,w.T); return M,(H[2]/H[3]).mean()/zl.mean()-1,np.sqrt(np.mean(o.fun**2))
def noisy(M,s): return M@T(R.from_rotvec(rng.normal(0,np.radians(s[1]),3)).as_matrix(),rng.normal(0,s[0],3))
def err(A,B): E=inv(A)@B; return np.linalg.norm(E[:3,3]),np.degrees(R.from_matrix(E[:3,:3]).magnitude())
def poses(n,head,s,turn=(30,30,30),turn_lens=(0,0,0),**k):
    """n still poses: camera answers T_C_Q, Vive answers T_W_G (stand) or T_H_G (head), and the truth"""
    A=[];B=[];Tr=[]
    while len(A)<n:
        WC=T_W_C@T(R.from_euler('xyz',rng.uniform(-25,25,3),degrees=True).as_matrix(),rng.uniform(-150,150,3)) if head else T_W_C
        z=rng.uniform(300,650); CQ=T((R.from_euler('xyz',rng.uniform(-1,1,3)*np.array(turn,float),degrees=True)*FACING).as_matrix(),[rng.uniform(-.5,.5)*z,rng.uniform(-.35,.35)*z,z]); m=read_cube(CQ,turn=turn_lens,**k)
        if m is None: continue
        G=noisy(WC@CQ@inv(T_G_Q),s); A.append(m); B.append(inv(noisy(WC@inv(T_H_C),s))@G if head else G); Tr.append(CQ)
    return A,B,Tr
def solve(a,b):
    """T_G_Q and T_S_C (S = Vive world or head tracker): OpenCV first, then all poses with position / 1 mm and turn / 0.4 deg, soft-L1"""
    r=cv2.calibrateRobotWorldHandEye([x[:3,:3] for x in a],[x[:3,3] for x in a],[x[:3,:3] for x in b],[x[:3,3] for x in b],method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH); g,c=inv(T(r[0],r[1].ravel())),inv(T(r[2],r[3].ravel())); a,b=np.array(a),np.array(b)
    un=lambda x:(g@T(R.from_rotvec(x[3:6]).as_matrix(),x[:3]),c@T(R.from_rotvec(x[9:]).as_matrix(),x[6:9]))
    def f(x): G,C=un(x); L=b@G; M=C@a; return np.r_[(L-M)[:,:3,3].ravel(),R.from_matrix(np.transpose(L[:,:3,:3],(0,2,1))@M[:,:3,:3]).as_rotvec().ravel()/np.radians(.4)]
    return un(least_squares(f,np.zeros(12),loss='soft_l1',x_scale=np.r_[[1]*3,[.01]*3,[1]*3,[.01]*3]).x)
def only_camera(a,b,g,c):
    """head stage: T_G_Q is kept from the stand, only T_H_C is solved"""
    a,b=np.array(a),np.array(b); L=b@g; un=lambda x:c@T(R.from_rotvec(x[3:]).as_matrix(),x[:3])
    def f(x): M=un(x)@a; return np.r_[(L-M)[:,:3,3].ravel(),R.from_matrix(np.transpose(L[:,:3,:3],(0,2,1))@M[:,:3,:3]).as_rotvec().ravel()/np.radians(.4)]
    return un(least_squares(f,np.zeros(6),loss='soft_l1',x_scale=[1,1,1,.01,.01,.01]).x)
def differ(a,b,g,c): return np.array([err(y@g@T_Q_B,c@x@T_Q_B) for x,y in zip(a,b)])                               # at base_link: mm, deg
LIMITS={('2 stations',0):(2,1,4,2),('4 stations',0):(2,1,4,2),('4 stations',1):(4,1,7,2)}
def limits(only=None):
    print('LIMITS: 30 poses to calibrate, 20 other poses to test, all values at base_link. Median over 200 made-up set-ups that have no fault. Head: T_G_Q kept from the stand')
    for (nm,s),h in [(x,h) for h in(0,1) for x in VIVE.items()]:
        if only and only!=f"{'head' if h else 'stand'}{nm[0]}": continue
        q=[]
        for _ in range(200):
            a,b,_t=poses(30,0,s); g,c=solve(a,b)
            if h: a,b,_t=poses(30,1,s); c=only_camera(a,b,g,solve(a,b)[1])
            a,b,_t=poses(20,h,s); e=differ(a,b,g,c); q.append(np.r_[np.median(e,0),np.percentile(e,90,0),e[:,0].max()])
        q=np.array(q); m=np.median(q,0); L=LIMITS.get((nm,h)); ok='' if L is None else f' | limits {L[0]} mm {L[1]} deg, 9 of 10 below {L[2]} mm {L[3]} deg: passed by {np.mean((q[:,0]<L[0])&(q[:,1]<L[1])&(q[:,2]<L[2])&(q[:,3]<L[3])&(q[:,4]<10)):.0%}'
        print(f"  camera on {'head ' if h else 'stand'}, {nm}: median {m[0]:.1f} mm {m[1]:.1f} deg, 9 of 10 below {m[2]:.1f} mm {m[3]:.1f} deg{ok}",flush=True)
def hidden():
    print('HIDDEN: one planted camera fault, almost no noise. What the comparison shows, and how wrong the cube really is in the camera')
    for nm,sz,kt in(('no fault',1.,K),('marker 1 % larger than assumed',1.01,K),('marker 40 mm, assumed 38 mm',40/38,K),('focal length 1 % off',1.,K*np.array([[1.01,1,1],[1,1.01,1],[1,1,1]])),('picture centre off by 10 px in x and y',1.,K+np.array([[0,0,10],[0,0,10],[0,0,0]])),('right lens turned 0.1 deg sideways',1.,.1),('right lens turned 0.3 deg sideways',1.,.3)):
        tn=(0,0 if hasattr(kt,'shape') else kt,0); kt=kt if hasattr(kt,'shape') else K; s=(1e-6,1e-6); a,b,_t=poses(30,0,s,px=.05,size=sz,Ktrue=kt,turn_lens=tn); g,c=solve(a,b); a,b,t=poses(60,0,s,px=.05,size=sz,Ktrue=kt,turn_lens=tn); e=differ(a,b,g,c); d=np.linalg.norm([x[:3,3]-y[:3,3] for x,y in zip(a,t)],axis=1)
        print(f'  {nm:40s} comparison shows {np.median(e[:,0]):.1f} mm | cube really wrong by {np.median(d):.1f} mm | tracker to cube {np.linalg.norm(g[:3,3]):.1f} mm (CAD 118.0)',flush=True)
def turning():
    print('TURNING: spread of the turns (singular values about the mean, deg) and error of T_G_Q, 2 stations, stand, 30 poses, 10 runs each')
    for rg in((30,30,30),(45,0,45),(30,5,30),(15,15,15),(45,5,5),(45,0,0)):
        o=[];sv=[]
        for _ in range(10): a,b,_t=poses(30,0,VIVE['2 stations'],turn=rg); o.append(err(solve(a,b)[0],T_G_Q)[0]); Rm=R.from_matrix(np.array(b)[:,:3,:3]); v=(Rm.mean().inv()*Rm).as_rotvec(); sv.append(np.degrees(np.linalg.svd(v-v.mean(0),compute_uv=False)/30**.5))
        s=np.median(sv,0); print(f'  turned up to +-{rg} deg: spread {s[0]:.1f} {s[1]:.1f} {s[2]:.1f} | T_G_Q wrong by {np.median(o):.1f} mm, worst {max(o):.1f} | rule "second value at least 10": {"used" if s[1]>=10 else "refused"}',flush=True)
def ruler():
    print('RULER: gripper pushed along a ruler, 0/100/200/300 mm, 3 passes, gripper not turned. Slope error in %, limit 0.5 %. Share of 80 runs that fail (Vive 2000)')
    S=np.repeat([0.,100,200,300],3)
    def slope(X): X=X-X.mean(0); s=S-S.mean(); v=(X*s[:,None]).sum(0)/(s@s); return 100*(np.linalg.norm(v)-1)
    CQ=T((R.from_euler('xyz',[8,-10,5],degrees=True)*FACING).as_matrix(),[0,0,0])
    for nm,d0,d in(('across the picture',[-150,0,450.],[1,0,0.]),('away from the camera',[0,0,330.],[0,0,1.])):
        for f,sz,kt in(('no fault',1.,K),('marker 1 % larger',1.01,K),('marker 2 % larger',1.02,K),('focal length 1 % off',1.,K*np.array([[1.01,1,1],[1,1.01,1],[1,1,1]]))):
            r=[]
            for _ in range(80): r.append(slope(np.array([read_cube(T(CQ[:3,:3],np.array(d0)+x*np.array(d)),size=sz,Ktrue=kt)[:3,3] for x in S])))
            print(f'  cube, {nm:22s} {f:22s} slope error {np.median(r):+.2f} % (5 to 95 % of runs {np.percentile(r,5):+.2f} to {np.percentile(r,95):+.2f}) | fails {np.mean(np.abs(r)>.5):.0%}',flush=True)
    for nm,s in VIVE.items():
        r=[slope(np.array([[x,0,0]+rng.normal(0,s[0],3) for x in S])) for _ in range(2000)]; print(f'  Vive, {nm}: slope error 5 to 95 % of runs {np.percentile(r,5):+.2f} to {np.percentile(r,95):+.2f} | fails {np.mean(np.abs(r)>.5):.0%}')
def distance():
    print('DISTANCE CHECK: distance from the two eyes against distance from the marker size in the left eye, median over 50 pictures, 40 runs. Limit 0.5 %. And the epipolar miss of 300 scene points, limit 1.0 px')
    for nm,sz,tn in(('no fault',1.,(0,0,0)),('right lens 0.05 deg sideways',1.,(0,.05,0)),('right lens 0.1 deg sideways',1.,(0,.1,0)),('right lens 0.3 deg sideways',1.,(0,.3,0)),('right lens 0.1 deg up',1.,(.1,0,0)),('marker 0.5 % larger',1.005,(0,0,0)),('marker 1 % larger',1.01,(0,0,0))):
        o=[];w=[]
        for _ in range(40):
            v=[]
            while len(v)<50:
                z=rng.uniform(300,650); CQ=T((R.from_euler('xyz',rng.uniform(-30,30,3),degrees=True)*FACING).as_matrix(),[rng.uniform(-.5,.5)*z,rng.uniform(-.35,.35)*z,z]); m=read_cube(CQ,size=sz,turn=tn,full=True)
                if m: v.append(m[1]); w.append(np.linalg.norm(m[0][:3,3]-CQ[:3,3]))
            o.append(100*np.median(v))
        z=rng.uniform(400,3000,300); X=np.c_[rng.uniform(-.9,.9,300)*z,rng.uniform(-.6,.6,300)*z,z]; a,b=two_eyes(X,np.zeros(3),np.zeros(3),K,K,tn); a=cv2.undistortPoints((a+rng.normal(0,.3,a.shape))[:,None],K,D)[:,0]; b=cv2.undistortPoints((b+rng.normal(0,.3,b.shape))[:,None],K,D)[:,0]
        print(f"  {nm:30s} difference {np.median(o):+.2f} % (all runs {min(o):+.2f} to {max(o):+.2f}), stopped {np.mean(np.abs(o)>.5):.0%} | epipolar miss {651*np.median(abs(a[:,1]-b[:,1])):.2f} px | cube wrong by {np.median(w):.1f} mm",flush=True)
if __name__=='__main__': {'limits':limits,'hidden':hidden,'turning':turning,'ruler':ruler,'distance':distance}[sys.argv[1]](*sys.argv[2:])
