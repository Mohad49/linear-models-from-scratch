import numpy as np
from metrics import accuracy
class LinearClassifier:
    def __init__(self,n_classes=10): self.n_classes=n_classes; self.W=None; self.b=None
    def _one_hot(self,y):
        y=np.asarray(y,int).ravel(); z=np.zeros((len(y),self.n_classes)); z[np.arange(len(y)),y]=1.; return z
    def fit(self,X,y):
        X=np.asarray(X,float); theta=np.linalg.lstsq(np.c_[np.ones(len(X)),X],self._one_hot(y),rcond=None)[0]; self.b=theta[0]; self.W=theta[1:].T; return self
    def decision_function(self,X): return np.asarray(X,float)@self.W.T+self.b
    def predict(self,X): return np.argmax(self.decision_function(X),axis=1)
    def score(self,X,y): return accuracy(y,self.predict(X))
    def n_parameters(self): return self.W.size+self.b.size
