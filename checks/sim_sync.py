"""Made-up data for PLAN.md step 3, the clock match by turning speed.   python sim_sync.py coarse|fine
coarse: the offset is NOT known. Which rule finds it, and does the rule refuse bad takes?   fine: burst by burst, what a hidden Vive delay does.
Cube 30/s, angle noise 0.4 deg, 10 % of pictures lost. Vive 250/s, angle noise 0.1 deg. Drift 50 ppm."""
import sys,numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
FS=100; rng=np.random.default_rng(0)
# ---------- coarse: turning speeds on a common 100/s grid
def smooth(x,s): n=int(4*s*FS)|1; k=np.exp(-.5*((np.arange(n)-n//2)/(s*FS))**2); return np.convolve(x,k/k.sum(),'same')
def motion(L,bursts,task):
    t=np.arange(int(L*FS))/FS; w=np.zeros((len(t),3))
    if task in('slow','normal'):
        for k in range(3): x=smooth(rng.normal(size=len(t)),.25); w[:,k]=dict(slow=8,normal=40)[task]*x/x.std()
    w[(t<5)|(t>L-5)]=0
    if task=='poses':                                                                          # still 2 to 3 s, then a turn of 15 to 50 deg
        x=10.
        while x<L-10:
            x+=2+rng.uniform(0,1); d=rng.uniform(.6,1.2); m=(t>=x)&(t<x+d)
            if not any(abs(x-c)<3 for c,_ in bursts): w[m,1]+=rng.uniform(15,50)/d*(1-np.cos(2*np.pi*(t[m]-x)/d))
            x+=d
    for c,f in bursts: d=5/f; m=abs(t-c)<d/2; w[m]=0; w[m,0]=np.radians(30)*2*np.pi*f*np.cos(2*np.pi*f*(t[m]-c+d/2))*57.2958; w[m,1]=.3*w[m,0]
    return w
def take(L,bursts,task,lost=(),cut=0.,other=False):
    """cube speed (nan = not seen), Vive speed, true shift. cut = seconds missing at the start of the Vive log, which begins 20 s before the camera"""
    w=motion(L,bursts,task); n=lambda x,s:np.linalg.norm(x+rng.normal(0,s,x.shape),axis=1); a=n(w,17); a[rng.random(len(a))<.1]=np.nan; t=np.arange(len(a))/FS
    for x,y in lost: a[(t>=x)&(t<y)]=np.nan
    if other: w=motion(L,human(L),task)
    z=np.zeros((20*FS,3)); return a,np.r_[n(z,5),n(w,5),n(z,5)][int(cut*FS):],1e9 if other else 20-cut
def match(a,b):
    """correlation of the whole cube take with the Vive log for every shift that keeps the take inside the log"""
    if len(b)<len(a): return np.array([0.]),np.array([-1.])
    m=np.isfinite(a)*1.; A=np.where(m>0,a,0); n=1<<int(np.ceil(np.log2(len(a)+len(b)))); C=lambda x,y:np.fft.irfft(np.conj(np.fft.rfft(x,n))*np.fft.rfft(y,n),n)[:len(b)-len(a)+1]
    N=m.sum(); Sx=A.sum(); Sy=C(m,b); v=(A@A-Sx**2/N)*(C(m,b*b)-Sy**2/N); return np.arange(len(b)-len(a)+1)/FS,(C(A,b)-Sx*Sy/N)/np.sqrt(np.maximum(v,1e-9))
equal=lambda L:[(8,2.),(L/2,2.),(L-8,2.)]
human=lambda L:[(8+rng.uniform(-1,1),2+rng.uniform(-.2,.2)),(L/2+rng.uniform(-10,10),2+rng.uniform(-.2,.2)),(L-8+rng.uniform(-1,1),2+rng.uniform(-.2,.2))]
def coarse():
    print('COARSE: offset unknown. Rule: take fully inside the Vive log, match at least 0.80, every other peak more than 0.1 s away at least 0.05 lower. 100 takes each')
    edges=lambda L:[w for c,_ in equal(L) for w in((c-1.55,c-.75),(c+.75,c+1.55))]
    for nm,good,mk in(('task, normal speed',1,lambda:take(180,human(180),'normal')),('task, slow',1,lambda:take(180,human(180),'slow')),('30 still poses with moves between',1,lambda:take(150,equal(150),'poses')),('nothing but three equal bursts',1,lambda:take(180,equal(180),'none')),
        ('slow task, start burst not seen',1,lambda:take(180,human(180),'slow',lost=[(0,12)])),('FAULT Vive log starts 15 s late, 30 poses',0,lambda:take(150,equal(150),'poses',cut=35)),('FAULT Vive log starts 15 s late, slow task',0,lambda:take(180,human(180),'slow',cut=35)),
        ('FAULT Vive log of another take, 30 poses',0,lambda:take(150,human(150),'poses',other=True)),('FAULT Vive log of another take, slow task',0,lambda:take(180,human(180),'slow',other=True)),('FAULT edges of every burst not seen, still',0,lambda:take(180,equal(180),'none',lost=edges(180)))):
        ac=wr=0; q=[]
        for _ in range(100):
            a,b,true=mk(); s,r=match(a,b); i=int(r.argmax()); far=abs(s-s[i])>.1; r2=r[far].max() if far.any() else -1; ok=r[i]>=.8 and r[i]-r2>=.05; ac+=ok; wr+=ok and abs(s[i]-true)>.05; q.append(r[i])
        print(f"  {nm:44s} accepted {ac:3d} | accepted with a wrong offset {wr} | match median {np.median(q):.2f}",flush=True)
# ---------- fine: poses, one burst at a time, same time window on both sides
def turn(t,B): a=np.stack([.2*np.sin(.7*t),.15*np.sin(.9*t+1),.1*np.sin(.5*t)],1); return a+sum((np.exp(-((t-c)/1.1)**4)[:,None]*np.radians(25)*np.stack([np.sin(2*np.pi*f*(t-c)),.4*np.sin(2*np.pi*f*1.13*(t-c)),.2*np.cos(2*np.pi*f*.9*(t-c))],1) for c,f in B),0)
def one(delay,L=180.,ppm=50e-6):
    B=[(c,2.2+rng.uniform(-.3,.3)) for c in(25,L/2,L-10)]; o=[]; n=lambda v,d:R.from_rotvec(v)*R.from_rotvec(rng.normal(0,np.radians(d)/3**.5,(len(v),3)))
    for c,_ in B:
        tc=np.arange(c-3,c+3,1/30)+rng.uniform(0,.03); tc=tc[rng.random(len(tc))>.1]; Rc=n(turn(tc,B),.4); tv=np.arange(c-4,c+4,.004); S=Slerp(tv*(1+ppm),n(turn(tv-delay(tv),B),.1))
        dt=np.diff(tc); k=dt<.07; a=((Rc[:-1].inv()*Rc[1:]).magnitude()/dt)[k]; t0,t1=tc[:-1][k],tc[1:][k]; cc=lambda x:np.corrcoef(a,(S(t0*(1+ppm)+x).inv()*S(t1*(1+ppm)+x)).magnitude()/(t1-t0))[0,1]
        g=np.arange(-.05,.05,.002); x=g[int(np.argmax([cc(v) for v in g]))]; f=np.arange(x-.002,x+.002,.0002); r=[cc(v) for v in f]; o.append(1e3*f[int(np.argmax(r))]); q=max(r)
    return o[0],o[1],o[2],o[1]-np.interp(B[1][0],[B[0][0],B[2][0]],[o[0],o[2]]),q
def fine():
    print('FINE: error of the clock match in ms at the start, middle and end burst (median of 30 takes), and what the middle-burst test shows. Limit of the test: 2 ms')
    for nm,d in(('no fault',lambda t:0*t),('Vive always 15 ms late',lambda t:0*t+.015),('Vive delay grows from 0 to 15 ms',lambda t:.015*t/180),('Vive delay jumps by 6 ms before the middle',lambda t:.006*(t>60)),('Vive delay jumps by 10 ms before the middle',lambda t:.010*(t>60))):
        A=np.array([one(d) for _ in range(30)]); m=np.median(A,0); e=abs(A[:,3]); print(f"  {nm:44s} start {m[0]:+5.1f} middle {m[1]:+5.1f} end {m[2]:+5.1f} | test shows median {np.median(e):.2f}, worst {e.max():.2f} | passes {np.mean(e<=2):.0%} | lowest match {A[:,4].min():.3f}",flush=True)
if __name__=='__main__': {'coarse':coarse,'fine':fine}[sys.argv[1]]()
