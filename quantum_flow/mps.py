"""Open-boundary MPS, second-order imaginary-time TEBD, no dense state in updates."""
import numpy as np
from scipy.linalg import expm

def mps_dense(A):
    v=A[0][0]
    for a in A[1:]: v=np.tensordot(v,a,axes=(-1,0))
    return v[...,0].reshape(-1)

def overlap(A,operator=None,sites=()):
    """Contract <A|O|A> for product operators, or norm."""
    env=np.ones((1,1))
    for i,a in enumerate(A):
        op=operator[sites.index(i)] if i in sites else np.eye(a.shape[1])
        env=np.einsum("ab,asr,st,btq->rq",env,a.conj(),op,a,optimize=True)
    return env[0,0].real

def mps_energy(A,h,x,g):
    norm=overlap(A)
    return (sum(overlap(A,[h],(i,)) for i in range(len(A)))+
            g*sum(overlap(A,[x,x],(i,i+1)) for i in range(len(A)-1)))/norm

def gate_pair(A,i,gate,chi):
    # Canonicalize around the bond so SVD truncation uses Schmidt weights.
    for j in range(i):
        l,n,r=A[j].shape
        q,R=np.linalg.qr(A[j].reshape(l*n,r))
        A[j]=q.reshape(l,n,-1); A[j+1]=np.tensordot(R,A[j+1],axes=(1,0))
    for j in range(len(A)-1,i+1,-1):
        l,n,r=A[j].shape
        q,R=np.linalg.qr(A[j].reshape(l,n*r).T)
        A[j]=q.T.reshape(-1,n,r); A[j-1]=np.tensordot(A[j-1],R.T,axes=(2,0))
    l,n,_=A[i].shape; r=A[i+1].shape[-1]
    theta=np.einsum("asm,mtb->astb",A[i],A[i+1])
    theta=np.einsum("uvst,astb->auvb",gate.reshape(n,n,n,n),theta)
    U,S,Vh=np.linalg.svd(theta.reshape(l*n,n*r),full_matrices=False)
    k=min(chi,len(S)); discarded=np.sum(S[k:]**2)/np.sum(S**2)
    A[i]=U[:,:k].reshape(l,n,k)
    A[i+1]=(S[:k,None]*Vh[:k]).reshape(k,n,r)
    return discarded

def ground_mps(model,n=8,chi=16,dt=.05,iterations=100):
    h,x=model.local_ops(n); d=model.d
    A=[np.eye(n)[0].reshape(1,n,1).copy() for _ in range(d)]
    local=expm(-dt*h/2)
    pair=expm(-dt*model.coupling*np.kron(x,x)/2)
    history=[]
    for k in range(iterations):
        for i in range(d): A[i]=np.einsum("st,atr->asr",local,A[i])
        discarded=0.
        # Symmetric gate ordering + onsite half steps (second order).
        for i in list(range(d-1))+list(reversed(range(d-1))):
            discarded+=gate_pair(A,i,pair,chi)
        for i in range(d): A[i]=np.einsum("st,atr->asr",local,A[i])
        A[0]/=np.sqrt(overlap(A))
        history.append(dict(tau=(k+1)*dt,energy=mps_energy(A,h,x,model.coupling),discarded=discarded,
                            max_bond=max(a.shape[-1] for a in A)))
    return A,history

def sample_born(A, count, rng, limit=6., grid_size=201):
    """Sequential position-basis sampling using a uniform quadrature grid.
    No dense wavefunction is formed; probabilities are approximate quadrature.
    Returns samples of |psi|^2, not the FK amplitude distribution.
    """
    from scipy.special import eval_hermite, gammaln
    n=A[0].shape[1]
    grid=np.linspace(-limit,limit,grid_size)
    j=np.arange(n)
    basis=np.exp(-grid[:,None]**2/2-.25*np.log(np.pi)
                 -.5*(j*np.log(2)+gammaln(j+1)))*eval_hermite(j[None,:],grid[:,None])
    B=[np.einsum("gs,asr->gar",basis,a) for a in A]
    right=[None]*(len(A)+1); right[-1]=np.ones((1,1))
    for i in range(len(A)-1,-1,-1):
        right[i]=np.einsum("gar,rs,gbs->ab",B[i],right[i+1],B[i].conj(),optimize=True)
        right[i]/=np.trace(right[i])
    left=np.ones((count,1)); result=np.empty((count,len(A)))
    for i,b in enumerate(B):
        candidates=np.einsum("na,gar->ngr",left,b,optimize=True)
        probs=np.einsum("ngr,rs,ngs->ng",candidates,right[i+1],candidates.conj(),optimize=True).real
        probs=np.maximum(probs,0); probs/=probs.sum(1,keepdims=True)
        cdf=np.cumsum(probs,axis=1); cdf[:,-1]=1.
        idx=np.sum(cdf<rng.random((count,1)),axis=1)
        result[:,i]=grid[idx]; left=candidates[np.arange(count),idx]
        left/=np.linalg.norm(left,axis=1,keepdims=True)
    return result
