import numpy as np
from metrics import r2_score
class LinearRegression:
    def __init__(self): self.theta=None; self.loss_history=[]; self.n_iter_=0
    def _add_bias(self,X):
        X=np.asarray(X,float); X=X.reshape(-1,1) if X.ndim==1 else X; return np.c_[np.ones(len(X)),X]
    def compute_loss(self,Xb,y,theta): return float(np.sum((Xb@theta-y)**2)/(2*len(y)))
    def fit_closed_form(self,X,y):
        Xb=self._add_bias(X); y=np.asarray(y,float).ravel(); self.theta=np.linalg.solve(Xb.T@Xb,Xb.T@y); self.loss_history=[]; self.n_iter_=0; return self
    def fit_gradient_descent(self,X,y,lr=.01,n_iter=1000,tol=None):
        Xb=self._add_bias(X); y=np.asarray(y,float).ravel(); m,d=Xb.shape; self.theta=np.zeros(d); self.loss_history=[]; self.n_iter_=0; old=None
        for i in range(n_iter):
            pred=Xb@self.theta; loss=self.compute_loss(Xb,y,self.theta); self.loss_history.append(loss); self.n_iter_=i+1
            if not np.isfinite(loss): print(f'Uyarı: GD ıraksadı, iterasyon {i+1}.'); break
            if old is not None and tol is not None and abs(old-loss)<tol: break
            self.theta-=lr*(Xb.T@(pred-y))/m; old=loss
        return self
    def predict(self,X):
        if self.theta is None: raise RuntimeError('Model henüz eğitilmedi.')
        return self._add_bias(X)@self.theta
    def score(self,X,y): return r2_score(y,self.predict(X))
