import os, numpy as np, matplotlib.pyplot as plt
RESULTS_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'results'); os.makedirs(RESULTS_DIR,exist_ok=True)
def _save(fig,filename): path=os.path.join(RESULTS_DIR,filename); fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig); print('Kaydedildi:',path)
def plot_regression_line(x,y,theta,filename='regression_line_bmi.png'):
 fig,ax=plt.subplots(figsize=(6,4)); x=np.asarray(x); o=np.argsort(x); ax.scatter(x,y,s=16,alpha=.65,label='Gerçek'); ax.plot(x[o],theta[0]+theta[1]*x[o],c='crimson',label='Doğru'); ax.set(title='BMI ile doğrusal regresyon',xlabel='BMI',ylabel='Hastalık ilerleme skoru'); ax.legend(); _save(fig,filename)
def plot_pred_vs_true(y_true,y_pred,filename='pred_vs_true.png'):
 fig,ax=plt.subplots(figsize=(5,5)); y_true=np.asarray(y_true); y_pred=np.asarray(y_pred); lo=min(y_true.min(),y_pred.min()); hi=max(y_true.max(),y_pred.max()); ax.scatter(y_true,y_pred,s=18,alpha=.7); ax.plot([lo,hi],[lo,hi],'r--',label='y=x'); ax.set(title='Gerçek-Tahmin',xlabel='Gerçek',ylabel='Tahmin'); ax.legend(); _save(fig,filename)
def plot_residuals(y_pred,y_true,filename='residuals.png'):
 fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(y_pred,np.asarray(y_true)-np.asarray(y_pred),s=18,alpha=.7); ax.axhline(0,color='r',ls='--'); ax.set(title='Artık grafiği',xlabel='Tahmin',ylabel='Artık'); _save(fig,filename)
def plot_loss_curves(loss_dict,filename='loss_curves_lr.png'):
 fig,ax=plt.subplots(figsize=(7,4));
 for lr,loss in loss_dict.items():
  a=np.asarray(loss,float); a=np.where(np.isfinite(a)&(a>0),a,np.nan); ax.plot(a,label=f'γ={lr}')
 ax.set_yscale('log'); ax.set(title='Öğrenme oranı ve kayıp',xlabel='İterasyon',ylabel='J(θ) (log)'); ax.legend(); _save(fig,filename)
def plot_confusion_matrix(cm,class_names=None,title='Hata Matrisi',filename='confusion_matrix_digits.png'):
 fig,ax=plt.subplots(figsize=(7,6)); ax.imshow(cm,cmap='Blues'); n=len(cm); names=class_names or [str(i) for i in range(n)]; ax.set_xticks(range(n),names); ax.set_yticks(range(n),names); ax.set(xlabel='Tahmin',ylabel='Gerçek',title=title)
 for i in range(n):
  for j in range(n): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8)
 _save(fig,filename)
def plot_weight_templates(W,image_shape=(8,8),filename='weight_templates.png'):
 fig,axes=plt.subplots(2,5,figsize=(10,4.5)); v=np.max(np.abs(W))
 for k,ax in enumerate(axes.ravel()): ax.imshow(W[k].reshape(image_shape),cmap='seismic',vmin=-v,vmax=v); ax.set_title(f'Sınıf {k}'); ax.axis('off')
 _save(fig,filename)
def plot_roc_curve(fpr,tpr,auc_value,marked_points=None,filename='roc_curve.png'):
 fig,ax=plt.subplots(figsize=(5.5,5)); ax.plot(fpr,tpr,label=f'ROC (AUC={auc_value:.4f})'); ax.plot([0,1],[0,1],'k--',label='Rastgele')
 for thr,(x,y) in (marked_points or {}).items(): ax.scatter([x],[y],label=f'eşik={thr}')
 ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='FPR',ylabel='TPR',title='ROC eğrisi'); ax.legend(); _save(fig,filename)
