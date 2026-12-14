"""Positive MPS guide and importance-sampled projector Monte Carlo."""
import numpy as np
from scipy.special import eval_hermite,gammaln,logsumexp
from .particles import ess

def mps_derivatives(A,x):
    """Evaluate real MPS amplitude, gradient, and Laplacian by contractions."""
    n=A[0].shape[1]; j=np.arange(n+2)
    xx=x[...,None]
    phi=np.exp(-xx**2/2-.25*np.log(np.pi)-.5*(j*np.log(2)+gammaln(j+1)))*eval_hermite(j,xx)
    f=phi[...,:n]
    df=-xx*f
    df[...,1:]+=np.sqrt(2*np.arange(1,n))*phi[...,:n-1]
    ddf=(xx**2-2*np.arange(n)-1)*f
    mats=[[np.einsum('bs,asr->bar',arr[:,i],a) for i,a in enumerate(A)] for arr in (f,df,ddf)]
    def contract(i=-1,order=0):
        v=np.ones((len(x),1))
        for k in range(len(A)):
            v=np.einsum('ba,bar->br',v,mats[order if k==i else 0][k])
        return v[:,0]
    return contract(),np.stack([contract(i,1) for i in range(len(A))],axis=1),sum(contract(i,2) for i in range(len(A)))

def gaussian_guide(x,alpha=1.):
    return -alpha*x, alpha**2*np.sum(x*x,axis=1)-alpha*x.shape[1]

def mps_guide(A,x,epsilon=1e-3):
    """g=sqrt(psi_MPS²+epsilon² exp(-|x|²/2)).
    A broad Gaussian floor avoids exact guide nodes and sign changes."""
    p,dp,lp=mps_derivatives(A,x)
    q=epsilon*np.exp(-.25*np.sum(x*x,axis=1))
    dq=-.5*x*q[:,None]; lq=(.25*np.sum(x*x,axis=1)-.5*x.shape[1])*q
    r=p*p+q*q
    r=np.maximum(r,1e-300)
    v=(p[:,None]*dp+q[:,None]*dq)/r[:,None]
    lap=(p*lp+q*lq+np.sum(dp*dp+dq*dq,axis=1))/r-np.sum(v*v,axis=1)
    return v,lap

def run_guided(model,guide,n=1500,dt=.025,steps=180,seed=0):
    """Euler drift-diffusion plus trapezoidal local-energy branching.
    Finite-step and population bias remain; no Metropolis correction."""
    rng=np.random.default_rng(seed)
    x=rng.normal(scale=.7,size=(n,model.d)); hist=[]
    v,lap=guide(x); e=model(x)-.5*lap
    for _ in range(steps):
        y=x+dt*v+np.sqrt(dt)*rng.normal(size=x.shape)
        vy,ly=guide(y); ey=model(y)-.5*ly
        lw=-.5*dt*(e+ey); w=np.exp(lw-logsumexp(lw))
        mean=w@ey
        hist.append((mean,np.sqrt(w@((ey-mean)**2)),ess(w)/n))
        idx=rng.choice(n,n,p=w)
        x,v,e=y[idx],vy[idx],ey[idx]
    return x,np.array(hist)
