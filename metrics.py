import numpy as np

def mae(y_true,y_pred): return float(np.mean(np.abs(np.asarray(y_true,float)-np.asarray(y_pred,float))))
def mse(y_true,y_pred): return float(np.mean((np.asarray(y_true,float)-np.asarray(y_pred,float))**2))
def rmse(y_true,y_pred): return float(np.sqrt(mse(y_true,y_pred)))
def medae(y_true,y_pred): return float(np.median(np.abs(np.asarray(y_true,float)-np.asarray(y_pred,float))))
def r2_score(y_true,y_pred):
    y_true,y_pred=np.asarray(y_true,float),np.asarray(y_pred,float); ss_res=np.sum((y_true-y_pred)**2); ss_tot=np.sum((y_true-y_true.mean())**2)
    return float(1-ss_res/ss_tot) if ss_tot else 0.0

def confusion_matrix(y_true,y_pred,n_classes=None):
    y_true,y_pred=np.asarray(y_true,int).ravel(),np.asarray(y_pred,int).ravel()
    if n_classes is None: n_classes=int(max(y_true.max(initial=0),y_pred.max(initial=0)))+1
    cm=np.zeros((n_classes,n_classes),int)
    for a,p in zip(y_true,y_pred):
        if 0<=a<n_classes and 0<=p<n_classes: cm[a,p]+=1
    return cm

def accuracy(y_true,y_pred): return float(np.mean(np.asarray(y_true)==np.asarray(y_pred)))
def _per_class_counts(y_true,y_pred,n_classes=None):
    cm=confusion_matrix(y_true,y_pred,n_classes); tp=np.diag(cm).astype(float); fp=cm.sum(0)-tp; fn=cm.sum(1)-tp; return tp,fp,fn,cm.sum(1).astype(float)
def _safe(n,d): return np.divide(n,d,out=np.zeros_like(np.asarray(n,dtype=float)),where=np.asarray(d)!=0)
def _average(v,s,a):
    if a=='macro': return float(np.mean(v))
    if a=='weighted': return float(np.sum(v*s)/np.sum(s)) if np.sum(s) else 0.0
    raise ValueError('average must be macro or weighted')
def precision(y_true,y_pred,average='binary',pos_label=1):
    tp,fp,fn,s=_per_class_counts(y_true,y_pred); v=_safe(tp,tp+fp)
    if average=='binary': return float(v[pos_label])
    if average is None: return v
    if average=='micro': return float(tp.sum()/(tp+fp).sum()) if (tp+fp).sum() else 0.0
    return _average(v,s,average)
def recall(y_true,y_pred,average='binary',pos_label=1):
    tp,fp,fn,s=_per_class_counts(y_true,y_pred); v=_safe(tp,tp+fn)
    if average=='binary': return float(v[pos_label])
    if average is None: return v
    if average=='micro': return float(tp.sum()/(tp+fn).sum()) if (tp+fn).sum() else 0.0
    return _average(v,s,average)
def f1(y_true,y_pred,average='binary',pos_label=1):
    tp,fp,fn,s=_per_class_counts(y_true,y_pred); p=_safe(tp,tp+fp); r=_safe(tp,tp+fn); v=_safe(2*p*r,p+r)
    if average=='binary': return float(v[pos_label])
    if average is None: return v
    if average=='micro': return float(tp.sum()/(tp.sum()+.5*(fp.sum()+fn.sum()))) if tp.sum()+.5*(fp.sum()+fn.sum()) else 0.0
    return _average(v,s,average)
def roc_curve(y_true,y_score):
    y_true,y_score=np.asarray(y_true,int).ravel(),np.asarray(y_score,float).ravel(); pos=np.sum(y_true==1); neg=np.sum(y_true==0); order=np.argsort(-y_score,kind='mergesort'); s,l=y_score[order],y_true[order]
    f=[0.]; t=[0.]; th=[np.inf]; tp=fp=i=0
    while i<len(s):
        val=s[i]; j=i
        while j<len(s) and s[j]==val:
            tp+=int(l[j]==1); fp+=int(l[j]==0); j+=1
        t.append(tp/pos if pos else 0.); f.append(fp/neg if neg else 0.); th.append(val); i=j
    return np.asarray(f),np.asarray(t),np.asarray(th)
def auc(fpr,tpr):
    fpr,tpr=np.asarray(fpr,float),np.asarray(tpr,float); return float(sum((fpr[i]-fpr[i-1])*(tpr[i]+tpr[i-1])/2 for i in range(1,len(fpr))))
