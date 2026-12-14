"""Weighted Brownian propagation and flow-assisted resampling."""
import time
import numpy as np
from scipy.special import logsumexp
from .flow import Flow

def ess(w):
    w=np.asarray(w)/np.sum(w)
    return 1/np.sum(w*w)

def fk_step(x,potential,dt,rng,substeps=1):
    y=x.copy(); logw=np.zeros(len(x)); h=dt/substeps
    for _ in range(substeps):
        z=y+np.sqrt(h)*rng.normal(size=y.shape)
        logw-=h*(potential(y)+potential(z))/2
        y=z
    logZ=logsumexp(logw)-np.log(len(x))
    w=np.exp(logw-logsumexp(logw))
    return y,w,logZ

def evolve(model,method="dmc",n=3000,dt=.15,iterations=30,substeps=3,train_steps=100,seed=0,initial_scale=1.5,coupling=None):
    """Both methods use identical FK propagation; only replacement differs.
    Flow replaces weighted target by an approximate neural transport, not an exact correction.
    """
    rng=np.random.default_rng(seed)
    x=rng.normal(scale=initial_scale,size=(n,model.d))
    coupling=coupling or ("quantile" if model.d==1 else "ot")
    history=[]; start=time.perf_counter()
    for k in range(iterations):
        y,w,logZ=fk_step(x,model,dt,rng,substeps)
        weighted_energy=np.dot(w,model(y))
        unique=np.nan; loss=np.nan
        if method=="dmc":
            idx=rng.choice(n,n,p=w); x=y[idx]
            unique=len(np.unique(idx))/n
        elif method=="flow":
            net=Flow(model.d,rng)
            loss=net.fit(x,y,w,steps=train_steps,batch=128 if coupling=="ot" else 256,coupling=coupling)[-20:].mean()
            x=net.sample(x)
        else: raise ValueError("method must be dmc or flow")
        history.append(dict(tau=(k+1)*dt,energy=model(x).mean(),weighted_energy=weighted_energy,
                            growth_energy=-logZ/dt,ess=ess(w)/n,unique=unique,loss=loss,
                            seconds=time.perf_counter()-start))
    return x,history
