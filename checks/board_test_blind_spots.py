# own test: does the board test (corner error after solving only the board pose, stereo) notice a wrong lens? and does a second, separate calibration notice it?
import numpy as np,cv2; rng=np.random.default_rng(5); cv2.setNumThreads(3)
K=np.array([[651.6,0,940.7],[0,651.1,585.8],[0,0,1.]]); D=np.array([.0459,-.02526,-.000685,.00278,0]); t10=np.array([-.0606,0,0])
g=np.array([[x*.045,y*.045,0] for y in range(1,6) for x in range(1,8)]); g=g-g.mean(0)
def view():
    while True:
        z=rng.uniform(.3,1.); r=cv2.Rodrigues(np.radians(rng.uniform(-45,45,3)))[0]; t=np.array([rng.uniform(-.9,.9)*z,rng.uniform(-.6,.6)*z,z]); X=g@r.T+t
        if (X[:,2]<.15).any(): continue
        a=cv2.projectPoints(X,np.zeros(3),np.zeros(3),K,D)[0][:,0]; b=cv2.projectPoints(X,np.zeros(3),t10,K,D)[0][:,0]
        if all((p>5).all() and (p[:,0]<1915).all() and (p[:,1]<1195).all() for p in(a,b)): return a+rng.normal(0,.2,a.shape),b+rng.normal(0,.2,b.shape)
V=[view() for _ in range(25)]
from scipy.optimize import least_squares
def score(K0,K1):
    E=[]
    for a,b in V:
        ok,r,t=cv2.solvePnP(g,a,K0,D,flags=cv2.SOLVEPNP_ITERATIVE)
        f=lambda x:np.r_[(cv2.projectPoints(g,x[:3],x[3:],K0,D)[0][:,0]-a).ravel(),(cv2.projectPoints(g@cv2.Rodrigues(x[:3])[0].T+x[3:],np.zeros(3),t10,K1,D)[0][:,0]-b).ravel()]
        E.append(least_squares(f,np.r_[r.ravel(),t.ravel()]).fun)
    return np.sqrt(np.mean(np.concatenate(E)**2))
s=np.array([[0,0,10],[0,0,10],[0,0,0.]]); f=np.array([[1.01,1,1],[1,1.01,1],[1,1,1]])
for n,a,b in(('right lens',K,K),('focal length 1 % off, both eyes',K*f,K*f),('centre 10 px off, both eyes',K+s,K+s),('centre 10 px off, one eye',K+s,K)): print(f'{n:34s} rms per coordinate {score(a,b):.2f} px')
for i in range(3):
    V=[view() for _ in range(25)]; rm,k,d,_,_,sd,_,_=cv2.calibrateCameraExtended([g.astype(np.float32)]*25,[a.astype(np.float32) for a,_ in V],(1920,1200),K.copy(),None,flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    print('own calibration',i,'off by: focal %.2f %%, centre %.2f %.2f px'%(100*(k[0,0]/K[0,0]-1),k[0,2]-K[0,2],k[1,2]-K[1,2]),'| own estimate of its error (sd) f %.2f px c %.2f %.2f px'%(sd[0,0],sd[2,0],sd[3,0]))
