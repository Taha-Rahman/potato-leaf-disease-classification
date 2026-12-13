"""Recompute new diagnostics from original saved out-of-fold NPZ predictions. No training.
Usage: python prediction_audit.py path/to/potato_journal_results_all.zip
"""
import sys, zipfile, io, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
root=Path(__file__).resolve().parent; figs=root.parent/'results'/'figures'; figs.mkdir(parents=True, exist_ok=True)
zip_path=Path(sys.argv[1]) if len(sys.argv)>1 else root/'potato_journal_results_all.zip'
models=['CNN','AlexNet_inspired','GoogLeNet_inspired','CNN_Inception_hybrid','MobileNetV2_transfer','ResNet50V2_transfer','CNN_no_augmentation','CNN_no_dropout_L2']
Z=zipfile.ZipFile(zip_path); results={}; reference=None; foldref=None
for m in models:
 parts=[np.load(io.BytesIO(Z.read(f'runs/rep0_fold{f}_{m}.npz'))) for f in range(5)]
 ix=np.concatenate([p['test_idx'] for p in parts]); order=np.argsort(ix); assert np.array_equal(ix[order],np.arange(4072))
 y=np.concatenate([p['y_true'] for p in parts])[order]; p=np.concatenate([p['probs'] for p in parts])[order].astype(float); folds=np.concatenate([np.full(len(a['y_true']),i) for i,a in enumerate(parts)])[order]
 assert np.allclose(p.sum(1),1,atol=1e-5) and np.all(np.isfinite(p)) and np.all(p>=0)
 if reference is None:reference=y;foldref=folds
 else:assert np.array_equal(y,reference) and np.array_equal(folds,foldref)
 pred=p.argmax(1); conf=p.max(1); ok=pred==y; bins=np.minimum((conf*10).astype(int),9)
 cal=[]
 for b in range(10):
  mask=bins==b
  if mask.any():cal.append((b,int(mask.sum()),float(conf[mask].mean()),float(ok[mask].mean())))
 ece=sum(n*abs(c-a) for b,n,c,a in cal)/len(y); brier=np.mean(np.sum((p-np.eye(3)[y])**2,axis=1)); nll=-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean()
 results[m]=dict(y=y,p=p,ok=ok,conf=conf,fold=folds,cal=cal,ece=ece,brier=brier,nll=nll,pred=pred)
def save(name,head,rows):
 with open(root/name,'w',newline='') as f:w=csv.writer(f);w.writerow(head);w.writerows(rows)
save('calibration_metrics.csv',['model','accuracy','mean_confidence','ECE_10_equal_width','multiclass_Brier_sum','pooled_log_loss','incorrect_conf_ge_0.95'],[(m,r['ok'].mean(),r['conf'].mean(),r['ece'],r['brier'],r['nll'],int((~r['ok']&(r['conf']>=.95)).sum())) for m,r in results.items()])
a=results['AlexNet_inspired']; thresholds=[0,.70,.80,.90,.95,.99]; rows=[]
for t in thresholds:
 mask=a['conf']>=t; n=int(mask.sum()); good=int(a['ok'][mask].sum()); late_healthy=int(((a['y']==2)&(a['pred']==1)&mask).sum()); rows.append((t,n,n/4072,good,n-good,good/n if n else float('nan'),late_healthy))
save('alexnet_confidence_thresholds.csv',['threshold','accepted','coverage','correct','errors','accepted_accuracy','accepted_late_blight_predicted_healthy'],rows)
save('alexnet_reliability_bins.csv',['bin','count','mean_confidence','observed_accuracy'],a['cal'])
paired=[]
for f in range(5):
 mask=a['fold']==f;m=results['MobileNetV2_transfer'];paired.append((f+1,int(mask.sum()),a['ok'][mask].mean(),m['ok'][mask].mean(),100*(a['ok'][mask].mean()-m['ok'][mask].mean()),a['ok'][~mask].mean()))
save('paired_fold_sensitivity.csv',['fold','n','alexnet_accuracy','mobilenet_accuracy','difference_percentage_points','alexnet_accuracy_excluding_this_fold'],paired)
# Sensitivity bounds: 35 two-image groups; group-average accuracy equals (C - 0.5*S)/4037,
# S = number of correct images among 70 paired members. Membership is not exported.
C=int(a['ok'].sum()); N=len(a['ok']); P=70; G=4037; Smin=max(0,C-(N-P)); Smax=min(C,P)
save('group_weighting_bounds.csv',['total_images','groups','paired_members','correct_images','min_group_accuracy','max_group_accuracy'],[(N,G,P,C,(C-.5*Smax)/G,(C-.5*Smin)/G)])
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(9,3.7)); colors=['#246B53','#376B9B']
for model,label,color in [('AlexNet_inspired','AlexNet-inspired',colors[0]),('MobileNetV2_transfer','MobileNetV2',colors[1])]:
 r=results[model]; cal=np.array(r['cal']);ax[0].plot(cal[:,2],cal[:,3],'-o',label=label,color=color,ms=4)
ax[0].plot([.3,1],[.3,1],'--',color='#777777',lw=1,label='Ideal');ax[0].set(xlim=(.3,1.01),ylim=(.3,1.01),xlabel='Mean confidence within bin',ylabel='Observed accuracy',title='(a) Reliability (10 equal-width bins)');ax[0].legend(frameon=False,fontsize=8);ax[0].grid(alpha=.15)
for model,label,color in [('AlexNet_inspired','AlexNet-inspired',colors[0]),('MobileNetV2_transfer','MobileNetV2',colors[1])]:
 r=results[model]; order=np.argsort(-r['conf'],kind='stable'); c=np.cumsum(~r['ok'][order]); k=np.arange(1,len(order)+1); valid=k>=int(.1*len(k));ax[1].plot(k[valid]/len(k),100*c[valid]/k[valid],label=label,color=color)
ax[1].set(xlabel='Coverage (fraction retained)',ylabel='Error among retained images (%)',title='(b) Confidence-ranked risk');ax[1].grid(alpha=.15);ax[1].legend(frameon=False,fontsize=8)
fig.tight_layout();fig.savefig(figs/'confidence_analysis.pdf');plt.close(fig)
# Classwise plot across main models, based solely on saved predictions.
fig,axs=plt.subplots(1,3,figsize=(10,3.55),sharey=True);names=['CNN','AlexNet','GoogLeNet','Hybrid','MobileNetV2','ResNet50V2'];cl=['Early blight','Healthy','Late blight'];x=np.arange(3);width=.12
for i,(m,nm) in enumerate(zip(models,names)):
 r=results[m];cm=confusion_matrix(r['y'],r['pred'],labels=[0,1,2]);d=np.diag(cm);prec=d/cm.sum(0);rec=d/cm.sum(1);f1=2*prec*rec/(prec+rec)
 for ax,v in zip(axs,[prec,rec,f1]):ax.bar(x+(i-2.5)*width,100*v,width,label=nm,color=['#9DAEB0','#246B53','#D5A052','#719DA4','#376B9B','#9A739D'][i])
for ax,lab in zip(axs,['Precision','Recall','F1-score']):ax.set_xticks(x,cl,rotation=25,ha='right');ax.set_title(lab);ax.set_ylim(0,106);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axs[0].set_ylabel('Score (%)');h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=6,frameon=False,fontsize=8);fig.tight_layout(rect=(0,0,1,.9));fig.savefig(figs/'classwise_comparison.pdf');plt.close(fig)
print('calibration',[(m,round(r['ece'],6),round(r['brier'],6),round(r['conf'].mean(),6)) for m,r in results.items()]);print('thresholds',rows);print('paired',paired);print('bounds',(C-.5*Smax)/G,(C-.5*Smin)/G)
