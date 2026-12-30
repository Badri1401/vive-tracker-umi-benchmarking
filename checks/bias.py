# does the real corner finder (SPEC 3.6 settings) measure the marker size without bias? The 0.5 % limit of check_distance assumes noise only.
import cv2,numpy as np
cv2.setNumThreads(2); f=651.; d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); S=20; W=170; ss=6
def sheet(i):
    m=cv2.resize(cv2.aruco.generateImageMarker(d,i,6*20),(38*S,38*S),interpolation=cv2.INTER_NEAREST); m=cv2.copyMakeBorder(m,3*S,3*S,3*S,3*S,cv2.BORDER_CONSTANT,value=255); return cv2.copyMakeBorder(m,200,200,200,200,cv2.BORDER_CONSTANT,value=235)   # white cube body behind the 44 mm pad
im=sheet(21); c0=200+3*S
def one(z,tilt,blur,gain,rng):
    a=rng.uniform(0,6.28); R=cv2.Rodrigues(np.radians(tilt)*np.array([np.cos(a),np.sin(a),0]))[0]@cv2.Rodrigues(np.array([0,0,rng.uniform(0,6.28)]))[0]; C=rng.uniform(-.5,.5,2)+W/2
    K=np.array([[f,0,C[0]],[0,f,C[1]],[0,0,1.]]); A=np.array([[1/S,0,-(c0+19*S)/S+.5/S],[0,1/S,-(c0+19*S)/S+.5/S],[0,0,1.]]); H=np.array([[ss,0,ss/2-.5],[0,ss,ss/2-.5],[0,0,1.]])@K@np.c_[R[:,0],R[:,1],[0,0,z]]@A
    o=cv2.warpPerspective(cv2.GaussianBlur(im,(0,0),1.5),H,(W*ss,W*ss),flags=cv2.INTER_LINEAR,borderValue=90); o=cv2.resize(o,(W,W),interpolation=cv2.INTER_AREA).astype(np.float32); o=cv2.GaussianBlur(o,(0,0),blur)*gain+12
    o=np.clip(o+rng.normal(0,2.5,o.shape),0,255).astype(np.uint8); p=np.array([[-19,-19],[19,-19],[19,19],[-19,19.]]); q=(K@(R@np.c_[p,np.zeros(4)].T+np.array([[0],[0],[z]]))).T; return o,q[:,:2]/q[:,2:]
p=cv2.aruco.DetectorParameters(); p.cornerRefinementMethod=1; p.cornerRefinementWinSize=5; p.relativeCornerRefinmentWinSize=.3; p.minMarkerPerimeterRate=.05; D=cv2.aruco.ArucoDetector(d,p)
side=lambda q:np.sqrt(abs(np.cross(q[2]-q[0],q[3]-q[1]))/2)
for nm,gain in(('normal exposure',.7),('white clipped at 255',1.35)):
    for blur in(.6,1.,1.5):
        r=[]
        for z in(300,400,500,650):
            rng=np.random.default_rng(int(z)); v=[]
            for _ in range(50):
                o,q=one(z,rng.uniform(0,45),blur,gain,rng); b=np.full((420,420),90,np.uint8); b[125:125+W,125:125+W]=o; c,i,_=D.detectMarkers(b)
                if i is not None and 21 in i: v.append(100*(side(c[list(i.ravel()).index(21)][0]-125)/side(q)-1))
            r.append(f'{z} mm: {np.median(v):+.2f} % (n {len(v)})')
        print(f'{nm:22s} blur {blur} px | measured marker size against truth:',' | '.join(r),flush=True)
