"""Small NumPy conditional flow matching network with explicit Adam.
No autograd/GPU dependency; the input is (position, auxiliary time).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

class Flow:
    def __init__(self,d,rng,width=64):
        self.rng=rng
        self.params=[rng.normal(size=(d+1,width))*np.sqrt(2/(d+1)),np.zeros(width),
                     rng.normal(size=(width,width))*np.sqrt(2/width),np.zeros(width),
                     rng.normal(size=(width,d))*.02,np.zeros(d)]
        self.m=[np.zeros_like(p) for p in self.params]
        self.v=[np.zeros_like(p) for p in self.params]
        self.iter=0

    def forward(self,x,t,cache=False):
        W,b,U,c,A,e=self.params
        t=np.broadcast_to(t,(len(x),1))
        z=np.concatenate([x,t],axis=1)
        h=np.tanh(z@W+b); k=np.tanh(h@U+c)
        out=k@A+e
        return (out,z,h,k) if cache else out

    def fit(self,source,target,weights,steps=200,batch=256,lr=.002,coupling="independent"):
        """Draw weighted target endpoints; optionally use exact 1D quantile coupling."""
        rng=self.rng
        weights=np.asarray(weights,dtype=float); weights=weights/weights.sum()
        losses=[]
        if coupling=="quantile":
            if source.shape[1]!=1: raise ValueError("quantile coupling is 1D only")
            sx=np.sort(source[:,0]); order=np.argsort(target[:,0])
            tx=target[order,0]; cdf=np.cumsum(weights[order]); cdf[-1]=1.
        elif coupling not in ("independent","ot"): raise ValueError("unknown coupling")
        for _ in range(steps):
            if coupling=="quantile":
                u=rng.random(batch)
                a=sx[np.minimum((u*len(sx)).astype(int),len(sx)-1),None]
                b=tx[np.searchsorted(cdf,u),None]
            else:
                a=source[rng.integers(len(source),size=batch)]
                b=target[rng.choice(len(target),size=batch,p=weights)]
                if coupling=="ot":
                    rows, cols=linear_sum_assignment(cdist(a,b,"sqeuclidean"))
                    b=b[cols[np.argsort(rows)]]
            t=rng.random((batch,1)); z=(1-t)*a+t*b
            y,z0,h,k=self.forward(z,t,True)
            diff=y-(b-a); losses.append(np.mean(diff**2))
            g=2*diff/diff.size
            W,B,U,C,A,E=self.params
            dk=(g@A.T)*(1-k*k); dh=(dk@U.T)*(1-h*h)
            grads=[z0.T@dh,dh.sum(0),h.T@dk,dk.sum(0),k.T@g,g.sum(0)]
            self.iter+=1
            for i,(p,grad) in enumerate(zip(self.params,grads)):
                self.m[i]=.9*self.m[i]+.1*grad
                self.v[i]=.999*self.v[i]+.001*grad**2
                p-=lr*(self.m[i]/(1-.9**self.iter))/(np.sqrt(self.v[i]/(1-.999**self.iter))+1e-8)
        return np.asarray(losses)

    def sample(self,x,steps=12):
        """Midpoint ODE integrator in auxiliary time."""
        x=x.copy(); dt=1/steps
        for i in range(steps):
            t=i*dt; k=self.forward(x,t)
            x+=dt*self.forward(x+dt*k/2,t+dt/2)
        return x

    def divergence(self,x,t):
        """Exact Jacobian trace of the tanh MLP (no Hutchinson noise)."""
        _,_,h,k=self.forward(x,t,True)
        W,b,U,c,A,e=self.params
        return np.einsum('ij,bj,jk,bk,ki->b',W[:-1],1-h*h,U,1-k*k,A,optimize=True)

    def sample_density(self,x,steps=32):
        """RK4 integration of state and log-density from standard Gaussian."""
        x=x.copy()
        logq=-.5*(np.sum(x*x,axis=1)+x.shape[1]*np.log(2*np.pi))
        dt=1/steps
        def rhs(x,t):return self.forward(x,t),-self.divergence(x,t)
        for i in range(steps):
            t=i*dt
            k1,l1=rhs(x,t); k2,l2=rhs(x+dt*k1/2,t+dt/2)
            k3,l3=rhs(x+dt*k2/2,t+dt/2); k4,l4=rhs(x+dt*k3,t+dt)
            x+=dt*(k1+2*k2+2*k3+k4)/6
            logq+=dt*(l1+2*l2+2*l3+l4)/6
        return x,logq
