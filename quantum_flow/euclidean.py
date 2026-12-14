"""Periodic Euclidean paths, Fourier-preconditioned HMC, transfer matrix."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp

@dataclass
class PathModel:
    beta: float=6.
    N: int=32
    omega2: float=1.
    quartic: float=.2
    @property
    def a(self): return self.beta/self.N
    def V(self,x): return .5*self.omega2*x*x+self.quartic*x**4
    def action(self,x):
        return np.sum((np.roll(x,-1,axis=-1)-x)**2/(2*self.a)+self.a*self.V(x),axis=-1)
    def grad(self,x):
        return (2*x-np.roll(x,1,axis=-1)-np.roll(x,-1,axis=-1))/self.a+self.a*(self.omega2*x+4*self.quartic*x**3)
    def cov_root(self,omega=1.):
        # Eigenvalues of the periodic harmonic action precision.
        k=np.arange(self.N); return 1/np.sqrt(4*np.sin(np.pi*k/self.N)**2/self.a+self.a*omega**2)
    def transform(self,z,omega=1.,inverse=False):
        scale=self.cov_root(omega)
        return np.fft.ifft(np.fft.fft(z,axis=-1)*(1/scale if inverse else scale),axis=-1).real
    def harmonic_corr(self,omega=1.):
        return np.fft.ifft(self.cov_root(omega)**2).real

def hmc(model,count=5000,burn=500,thin=2,chains=16,step=.16,leapfrog=12,seed=0):
    """Batched HMC in whitened harmonic coordinates. Returns (draw,chain,site)."""
    rng=np.random.default_rng(seed); z=rng.normal(size=(chains,model.N))
    def energy(z): return model.action(model.transform(z))
    def grad(z): return model.transform(model.grad(model.transform(z)))
    out=[]; accepted=0; total=0
    for k in range(burn+count*thin):
        p=rng.normal(size=z.shape); q=z.copy(); r=p-.5*step*grad(q)
        for j in range(leapfrog):
            q+=step*r
            if j<leapfrog-1:r-=step*grad(q)
        r-=.5*step*grad(q)
        dh=energy(q)+.5*np.sum(r*r,axis=1)-energy(z)-.5*np.sum(p*p,axis=1)
        take=np.log(rng.random(chains))<-dh
        z[take]=q[take]; accepted+=take.sum(); total+=chains
        if k>=burn and (k-burn)%thin==0:out.append(model.transform(z))
    return np.array(out),accepted/total

def transfer_reference(model,grid_size=301,limit=6.):
    """Quadrature tensor network Tr(T^N), and two-point function at all lags."""
    x=np.linspace(-limit,limit,grid_size); dx=x[1]-x[0]; a=model.a
    T=dx/np.sqrt(2*np.pi*a)*np.exp(-(x[:,None]-x[None,:])**2/(2*a)-a*(model.V(x[:,None])+model.V(x[None,:]))/2)
    lam,U=eigh(T); lam=np.maximum(lam,0)
    scale=lam[-1]; r=lam/scale; norm=np.sum(r**model.N)
    X=U.T@(x[:,None]*U)
    corr=np.array([np.sum(X**2*r[:,None]**(model.N-k)*r[None,:]**k)/norm for k in range(model.N)])
    weights=r**model.N/norm
    marginal=(U**2)@weights
    return dict(x=x,marginal=marginal,corr=corr,logZ=model.N*np.log(scale)+np.log(norm))

def observables(paths):
    return np.mean(paths**2,axis=-1),np.fft.ifft(np.abs(np.fft.fft(paths,axis=-1))**2,axis=-1).real/paths.shape[-1]

def autocorrelation(series):
    """Per-chain integrated autocorrelation estimate (initial positive pairs)."""
    a=np.asarray(series); a=a-a.mean(axis=0)
    n=len(a); f=np.fft.rfft(a,n=2*n,axis=0)
    c=np.fft.irfft(abs(f)**2,n=2*n,axis=0)[:n].mean(axis=1)
    if c[0]<=0:return np.nan
    c/=c[0]; pairs=c[1:-1:2]+c[2::2][:len(c[1:-1:2])]
    end=np.flatnonzero(pairs<=0); k=end[0] if len(end) else len(pairs)
    return 1+2*pairs[:k].sum()

def flow_importance(model,flow,rng,count=5000,steps=32):
    """Self-normalized importance correction with numerical CNF density."""
    z,logq=flow.sample_density(rng.normal(size=(count,model.N)),steps)
    x=model.transform(z)
    logq-=np.log(model.cov_root()).sum()
    lw=-model.action(x)-logq
    w=np.exp(lw-logsumexp(lw))
    return x,w,1/np.sum(w*w)
