"""Does cv2.aruco.CharucoDetector give corners in pixel-centre coordinates? Straight and tilted drawn boards, truth known.
Truth uses the convention of cv2.projectPoints and cornerSubPix as measured below on a plain chessboard corner."""
import cv2, numpy as np
print('OpenCV', cv2.__version__)
B=cv2.aruco.CharucoBoard((8,6),.030,.022,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)); det=cv2.aruco.CharucoDetector(B)
P=B.getChessboardCorners()[:,:2]/.030
S=60; big=B.generateImage((8*S,6*S),marginSize=0)                       # 1 square = 60 px, corner k lies between pixels: k*60-0.5
rng=np.random.default_rng(1)
def pic(H,ss=6,size=(900,700),blur=.8):                                  # H: board squares -> picture, pixel centres = whole numbers
    A=np.array([[ss,0,(ss-1)/2],[0,ss,(ss-1)/2],[0,0,1.]])                # to the large picture, averaged down by ss
    G=np.array([[1/S,0,.5/S],[0,1/S,.5/S],[0,0,1.]])                      # pixel of `big` -> squares
    L=cv2.warpPerspective(big,A@H@G,(size[0]*ss,size[1]*ss),borderValue=255,flags=cv2.INTER_LINEAR)
    g=cv2.GaussianBlur(cv2.resize(L,size,interpolation=cv2.INTER_AREA).astype(np.float32),(0,0),blur)
    return np.clip(g*.6+30+rng.normal(0,1.5,g.shape),0,255).astype(np.uint8)
for name,H in [('straight',np.array([[70.3,0,120.2],[0,70.3,110.7],[0,0,1.]])),('turned 20 deg',np.array([[62,-22,230.],[22,62,90],[0,0,1.]])),('tilted',np.array([[80,6,130.],[-4,70,120],[.02,.03,1.]]))]:
    g=pic(H); u=np.c_[P,np.ones(len(P))]@H.T; u=u[:,:2]/u[:,2:]
    c,i,_,_=det.detectBoard(g); i=i.ravel(); c=c.reshape(-1,2); d=c-u[i]
    r=cv2.cornerSubPix(g,c.reshape(-1,1,2).astype(np.float32).copy(),(5,5),(-1,-1),(3,50,1e-4)).reshape(-1,2)-u[i]
    f=lambda x:f"x {x[:,0].mean():+.3f} y {x[:,1].mean():+.3f} spread {x.std():.3f}"
    print(f'{name:14s} n {len(i)} | detectBoard {f(d)} | then cornerSubPix {f(r)}')
