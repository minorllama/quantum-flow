"""H = -1/2 Laplacian + V, open chain, hbar=m=1."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

@dataclass(frozen=True)
class Oscillator:
    d: int = 1
    omega2: float = 1.
    quartic: float = 0.
    coupling: float = 0.

    def __call__(self, x):
        x = np.asarray(x)
        return np.sum(.5*self.omega2*x*x + self.quartic*x**4, axis=-1) + self.coupling*np.sum(x[...,1:]*x[...,:-1], axis=-1)

    def local_ops(self, n):
        a = np.diag(np.sqrt(np.arange(1,n)), 1)
        x = (a+a.T)/np.sqrt(2)
        p = 1j*(a.T-a)/np.sqrt(2)
        # Project x^4 and p^2 from an enlarged basis, avoiding boundary artifacts.
        a = np.diag(np.sqrt(np.arange(1,n+4)),1)
        X = (a+a.T)/np.sqrt(2)
        P = 1j*(a.T-a)/np.sqrt(2)
        h = (.5*(P@P)+.5*self.omega2*(X@X)+self.quartic*np.linalg.matrix_power(X,4))[:n,:n].real
        return h, x

def grid_ground_state(potential, limit=6., n=800):
    """Dirichlet finite-difference reference in one dimension."""
    x = np.linspace(-limit,limit,n+2)[1:-1]
    h = x[1]-x[0]
    H = sparse.diags([-np.ones(n-1)/(2*h*h), np.ones(n)/h**2+potential(x[:,None]),-np.ones(n-1)/(2*h*h)],[-1,0,1],format="csr")
    E, vec = eigsh(H,k=1,which="SA")
    psi = vec[:,0]
    psi *= np.sign(psi.sum())
    psi /= np.sqrt(np.sum(psi**2)*h)
    return E[0], x, psi

def exact_fock(model,n):
    """Sparse exact diagonalization in the same local basis used by the MPS."""
    if n**model.d > 200_000:
        raise ValueError("Reference space too large")
    h,x = model.local_ops(n)
    I = sparse.eye(n,format="csr")
    def product(ops):
        z = sparse.csr_matrix([[1.]])
        for op in ops: z = sparse.kron(z,op,format="csr")
        return z
    H = sparse.csr_matrix((n**model.d,n**model.d))
    for i in range(model.d):
        ops=[I]*model.d; ops[i]=h; H+=product(ops)
    for i in range(model.d-1):
        ops=[I]*model.d; ops[i]=x; ops[i+1]=x; H+=model.coupling*product(ops)
    return eigsh(H,k=1,which="SA")
