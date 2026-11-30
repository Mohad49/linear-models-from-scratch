import sys,time,numpy as np
from sklearn.datasets import load_diabetes,load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report,roc_auc_score
import metrics as M
from linear_regression import LinearRegression
from linear_classifier import LinearClassifier
import visualization as V
SEED=42

def load_diabetes_data(scaled=True):
 d=load_diabetes(scaled=False); Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.2,random_state=SEED)
 if scaled:
  sc=StandardScaler().fit(Xtr); Xtr,Xte=sc.transform(Xtr),sc.transform(Xte)
 return Xtr,Xte,ytr,yte,d.feature_names
def load_digits_data():
 X,y=load_digits(return_X_y=True); return train_test_split(X/16.,y,test_size=.2,random_state=SEED,stratify=y)
def load_cancer_data():
 X,y=load_breast_cancer(return_X_y=True); y=1-y; Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y); sc=StandardScaler().fit(Xtr); return sc.transform(Xtr),sc.transform(Xte),ytr,yte
def regression_report(name,y,p): print(f'{name:<27} MAE={M.mae(y,p):7.2f} MSE={M.mse(y,p):9.2f} RMSE={M.rmse(y,p):7.2f} MedAE={M.medae(y,p):7.2f} R2={M.r2_score(y,p):.4f}')
def task_2_2():
 print('\n===== Görev 2.2 ====='); Xtr,Xte,ytr,yte,names=load_diabetes_data(False); a=LinearRegression().fit_closed_form(Xtr[:,2],ytr); p=a.predict(Xte[:,2]); print('BMI theta:',a.theta); regression_report('Basit (BMI)',yte,p); V.plot_regression_line(Xtr[:,2],ytr,a.theta)
 Xtr,Xte,ytr,yte,names=load_diabetes_data(True); cf=LinearRegression().fit_closed_form(Xtr,ytr); gd=LinearRegression().fit_gradient_descent(Xtr,ytr,lr=.1,n_iter=1000); pcf,p_gd=cf.predict(Xte),gd.predict(Xte); regression_report('Çoklu - kapalı form',yte,pcf); regression_report('Çoklu - eğim iniş',yte,p_gd); print('||theta_cf-theta_gd||=',np.linalg.norm(cf.theta-gd.theta)); print('Katsayılar:')
 for i in np.argsort(-np.abs(cf.theta[1:])): print(f'  {names[i]}: {cf.theta[i+1]:.4f}')
 V.plot_pred_vs_true(yte,pcf); V.plot_residuals(pcf,yte)
def task_2_3():
 print('\n===== Görev 2.3a ====='); Xtr,Xte,ytr,yte,_=load_diabetes_data(True); rates=[.001,.01,.1,.5,1.,1.5]; losses={}; print('lr | Son J | Test R2 | Durum')
 for lr in rates:
  m=LinearRegression().fit_gradient_descent(Xtr,ytr,lr=lr,n_iter=1000); losses[lr]=m.loss_history; last=losses[lr][-1]; status='yakınsadı' if np.isfinite(last) and last<=losses[lr][0] else 'ıraksadı'; print(lr,last,m.score(Xte,yte),status)
 V.plot_loss_curves(losses); cf=LinearRegression().fit_closed_form(Xtr,ytr)
 for tol in [1e-2,1e-3,1e-4]:
  m=LinearRegression().fit_gradient_descent(Xtr,ytr,lr=.1,n_iter=100000,tol=tol); print('tol',tol,'iter',m.n_iter_,'R2',m.score(Xte,yte),'theta farkı',np.linalg.norm(cf.theta-m.theta))
 print('\n===== Görev 2.3b ====='); Xtr,Xte,ytr,yte,_=load_diabetes_data(False)
 for lr in [1e-6,1e-5,1e-4]:
  m=LinearRegression().fit_gradient_descent(Xtr,ytr,lr=lr,n_iter=1000); print('ham lr',lr,'loss',m.loss_history[-1],'R2',m.score(Xte,yte))
 print('kapalı form ham R2',LinearRegression().fit_closed_form(Xtr,ytr).score(Xte,yte))
def task_3():
 print('\n===== Bölüm 3 ====='); Xtr,Xte,ytr,yte=load_digits_data(); Xb=np.c_[np.ones(len(Xtr)),Xtr]; print('Xb',Xb.shape,'rank',np.linalg.matrix_rank(Xb)); clf=LinearClassifier(10); t=time.perf_counter(); clf.fit(Xtr,ytr); train=time.perf_counter()-t; t=time.perf_counter(); yp=clf.predict(Xte); test=time.perf_counter()-t; cm=M.confusion_matrix(yte,yp,10); print('accuracy',M.accuracy(yte,yp),'train_s',train,'test_s',test,'params',clf.n_parameters()); V.plot_confusion_matrix(cm); V.plot_weight_templates(clf.W); print(classification_report(yte,yp,digits=4)); pairs=[]
 for i in range(10):
  for j in range(i+1,10): pairs.append((cm[i,j]+cm[j,i],i,j))
 print('En çok karışan çiftler:',sorted(pairs,reverse=True)[:3])
 for avg in ['macro','weighted']: print(avg,'P/R/F1',M.precision(yte,yp,avg),M.recall(yte,yp,avg),M.f1(yte,yp,avg))
 
 # KNN (k=3, L2) baseline: eğitim verisini saklar, tahmin aşamasını ölçer
 t=time.perf_counter(); Xmem=Xtr.copy(); ymem=ytr.copy(); knn_train=time.perf_counter()-t
 t=time.perf_counter();
 yp_knn=[]
 for batch in np.array_split(Xte, 6):
  d=((batch[:,None,:]-Xmem[None,:,:])**2).sum(axis=2); idx=np.argpartition(d,2,axis=1)[:,:3]; votes=ymem[idx]
  yp_knn.extend([np.bincount(row,minlength=10).argmax() for row in votes])
 knn_test=time.perf_counter()-t; print('KNN k=3 accuracy',M.accuracy(yte,yp_knn),'train_s',knn_train,'test_s',knn_test,'params',Xtr.size)
def task_4():
 print('\n===== Bölüm 4 ====='); Xtr,Xte,ytr,yte=load_cancer_data(); reg=LinearRegression().fit_closed_form(Xtr,ytr); scores=reg.predict(Xte); print('Test:',len(yte),'kanser=',yte.sum(),'iyi=',(yte==0).sum()); print('thr TP FP FN TN P R F1'); points={}
 for thr in [.3,.5,.7]:
  yp=(scores>=thr).astype(int); cm=M.confusion_matrix(yte,yp,2); tn,fp,fn,tp=cm.ravel(); print(thr,tp,fp,fn,tn,M.precision(yte,yp),M.recall(yte,yp),M.f1(yte,yp)); points[thr]=(fp/(fp+tn),tp/(tp+fn))
 fpr,tpr,thr=M.roc_curve(yte,scores); av=M.auc(fpr,tpr); print('AUC',av,'sklearn',roc_auc_score(yte,scores)); valid=np.where((tpr>=.95)&np.isfinite(thr))[0]; k=valid[np.argmax(thr[valid])]; print('en yüksek eşik TPR>=.95:',thr[k],'precision:',M.precision(yte,(scores>=thr[k]).astype(int))); V.plot_roc_curve(fpr,tpr,av,points)
TASKS={'2.2':task_2_2,'2.3':task_2_3,'3':task_3,'4':task_4}
if __name__=='__main__':
 for key in sys.argv[1:] or list(TASKS): TASKS[key]()
