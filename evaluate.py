import sys,json,time,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import numpy as np,pandas as pd,joblib
import pipeline as pp
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import *
from sklearn.inspection import permutation_importance,PartialDependenceDisplay
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT.parent;P=ROOT;R=P/'results';R.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf8')
protocol={'seed':42,'bootstrap':1000,'block_minutes':60,'cost_FN':10,'cost_FP':1,'accept':{'auc':.7,'ap_lift':1.5,'recall':.7,'false_alerts_day':2},'monitor':{'psi_warn':.1,'psi_critical':.25,'auc_drop':.05,'ap_relative_drop':.2},'decision':'shadow_only_until_acceptance','threshold_source':'validation May only','batch_labels':'delayed 24h; retrospective journal available after batch end','created_before_test':True}
def metrics(y,p,t):
 y=np.asarray(y);p=np.asarray(p);z=p>=t;tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();two=len(np.unique(y))==2
 return dict(n=len(y),positive=int(y.sum()),prevalence=float(y.mean()),ap=float(average_precision_score(y,p)) if y.sum() else None,auc=float(roc_auc_score(y,p)) if two else None,precision=float(precision_score(y,z,zero_division=0)),recall=float(recall_score(y,z,zero_division=0)) if y.sum() else None,f1=float(f1_score(y,z,zero_division=0)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),cost=int(10*fn+fp))
def savefig(name):plt.tight_layout();plt.savefig(R/(name+'.png'),dpi=160);plt.close()
def checks(d):
 required=['timestamp']+pp.AN+pp.DI;t=pd.to_datetime(d.get('timestamp',pd.Series([],dtype=str)),errors='coerce');numeric=d.reindex(columns=pp.AN+pp.DI).apply(pd.to_numeric,errors='coerce')
 return {'schema':set(required)<=set(d),'timestamp':bool(len(t) and t.notna().all()),'ordered':bool(t.is_monotonic_increasing),'unique':not bool(t.duplicated().any()),'finite':bool(np.isfinite(numeric.to_numpy()).all()),'digital':bool(d.reindex(columns=pp.DI).isin([0,1]).all().all()),'nonempty':len(d)>0,'pressure_range':bool(numeric[['TP2','TP3','Reservoirs']].ge(-1).all().all() and numeric[['TP2','TP3','Reservoirs']].le(20).all().all())}
def psi(a,b):
 edges=np.unique(np.r_[-np.inf,np.quantile(a,np.arange(.1,1,.1)),np.inf]);h=np.histogram(a,edges)[0]+.5;k=np.histogram(b,edges)[0]+.5;h=h/h.sum();k=k/k.sum();return float(np.sum((k-h)*np.log(k/h)))
def eventstats(idx,y,p,t):
 d=pd.DataFrame({'y':y,'a':p>=t},index=idx);new=d.a & (~d.a.shift(fill_value=False)|(d.index.to_series().diff()>pd.Timedelta('60s')));false=int((new & (d.y==0)).sum());days=len(d)/1440
 lead=[]
 for a,b in pp.EVENTS:
  a=pd.Timestamp(a);m=(d.index>=a-pd.Timedelta('24h'))&(d.index<a)
  if m.any():
   hit=d.loc[m & d.a];lead.append({'event':str(a),'covered_minutes':int(m.sum()),'detected':len(hit)>0,'lead_hours':float((a-hit.index.min()).total_seconds()/3600) if len(hit) else None})
 return dict(false_episodes=false,observed_days=days,false_episodes_day=false/days if days else None,events=lead)
if __name__=='__main__':
 dump(R/'protocol.json',protocol)
 s=json.loads((ROOT/'stage3/results/summary.json').read_text('utf8'));cols=s['features'];x=pd.read_csv(ROOT/'stage3/results/features.csv',index_col=0,parse_dates=True);y,valid=pp.label(x,pd.Timestamp('2020-06-08 17:58:17'));fit=(x.index<'2020-04-30')&valid;val=(x.index>='2020-05-01')&(x.index<'2020-05-31')&valid;final=(x.index<'2020-05-31')&valid
 model=joblib.load(ROOT/'stage3/results/model_v1.joblib');selection=clone(model).fit(x.loc[fit],y.loc[fit]);vp=selection.predict_proba(x.loc[val])[:,1];th=np.unique(np.r_[0,.5,vp,1+1e-9]);cost=[metrics(y.loc[val],vp,t)['cost'] for t in th];threshold=float(th[np.flatnonzero(np.array(cost)==min(cost))[-1]]);protocol['threshold']=threshold;dump(R/'protocol.json',protocol)
 test=pd.read_csv(ROOT/'stage3/results/test_locked.csv',index_col=0,parse_dates=True);yt=test.pop('target');pt=model.predict_proba(test)[:,1];other=pp.make(DecisionTreeClassifier(max_depth=6,min_samples_leaf=30,class_weight='balanced',random_state=42),cols).fit(x.loc[final],y.loc[final]);p2=other.predict_proba(test)[:,1];base=np.full(len(test),y.loc[final].mean())
 results={'threshold':threshold,'validation':metrics(y.loc[val],vp,threshold),'test':metrics(yt,pt,threshold),'test05':metrics(yt,pt,.5),'baseline':metrics(yt,base,threshold),'runner_up':metrics(yt,p2,threshold),'events':eventstats(test.index,yt,pt,threshold),'validation_events':eventstats(x.loc[val].index,y.loc[val],vp,threshold),'pr3_val_ap':s['selected']['val_ap']}
 rng=np.random.default_rng(42);blocks=[np.flatnonzero(np.arange(len(test))//60==i) for i in range((len(test)+59)//60)];boots=[];diff=[]
 for _ in range(1000):
  ix=np.concatenate([blocks[j] for j in rng.integers(0,len(blocks),len(blocks))]);a=np.asarray(yt)[ix]
  if len(np.unique(a))<2:continue
  m=metrics(a,pt[ix],threshold);boots.append([m['auc'],m['ap'],m['recall']]);diff.append(average_precision_score(a,pt[ix])-average_precision_score(a,p2[ix]))
 results['ci']={k:list(map(float,np.quantile(np.array(boots)[:,i],[.025,.975]))) for i,k in enumerate(['auc','ap','recall'])};results['paired_ap_delta_ci']=list(map(float,np.quantile(diff,[.025,.975])));results['bootstrap_valid']=len(boots);results['paired_p']=float(min(1,2*min((np.count_nonzero(np.array(diff)<=0)+1)/1001,(np.count_nonzero(np.array(diff)>=0)+1)/1001)))
 results['slices']={name:metrics(yt.loc[m],pt[m],threshold) for name,m in [('load',test.DV_eletric==1),('idle',test.DV_eletric==0),('night',test.index.hour<8),('day',test.index.hour>=8)] if m.sum()}
 ConfusionMatrixDisplay.from_predictions(yt,pt>=threshold,display_labels=['Норма','До отказа']);savefig('confusion')
 fig,ax=plt.subplots(1,2,figsize=(10,3.5));RocCurveDisplay.from_predictions(yt,pt,ax=ax[0],name='Дерево');PrecisionRecallDisplay.from_predictions(yt,pt,ax=ax[1],name='Дерево');ax[1].axhline(yt.mean(),ls='--',color='gray');savefig('curves')
 imp=permutation_importance(model,test,yt,scoring='average_precision',n_repeats=10,random_state=42,n_jobs=1);im=pd.DataFrame({'feature':cols,'mean':imp.importances_mean,'sd':imp.importances_std}).sort_values('mean',ascending=False);im.to_csv(R/'importance.csv',index=False);im.head(10).sort_values('mean').plot.barh(x='feature',y='mean',xerr='sd',legend=False,figsize=(8,4));plt.xlabel('Снижение AP');savefig('importance')
 top=im.feature.head(2).tolist();fig,ax=plt.subplots(1,2,figsize=(9,3.4));PartialDependenceDisplay.from_estimator(model,test,features=top,ax=ax,method='brute');savefig('pdp');results['important']=im.head(5).to_dict('records')
 local=[];z=pt>=threshold
 for name,mask in [('correct',z==np.asarray(yt)),('error',z!=np.asarray(yt))]:
  if mask.any():
   i=np.flatnonzero(mask)[0];a=model[:-1].transform(test.iloc[[i]]);tree=model[-1].tree_;nodes=model[-1].decision_path(a).indices;rules=[]
   for node in nodes:
    j=tree.feature[node]
    if j>=0:rules.append({'feature':cols[j],'raw':float(test.iloc[i,j]),'scaled':float(a[0,j]),'threshold_scaled':float(tree.threshold[node]),'branch':'<=' if a[0,j]<=tree.threshold[node] else '>'})
   local.append({'kind':name,'time':str(test.index[i]),'truth':int(yt.iloc[i]),'score':float(pt[i]),'prediction':int(z[i]),'rules':rules})
 results['local']=local;stress={}
 for name in ['noise1','noise5','missing1','missing5']:
  a=test.copy();level=.01 if '1' in name else .05
  if 'noise' in name:a[pp.AN]+=rng.normal(size=(len(a),len(pp.AN)))*x.loc[final,pp.AN].std().to_numpy()*level
  else:a=a.mask(rng.random(a.shape)<level)
  stress[name]=metrics(yt,model.predict_proba(a)[:,1],threshold)
 results['stress']=stress;pp.EVENTS.append(('2020-07-15 14:30','2020-07-15 19:00'))
 raw=pd.read_csv(ROOT/'data/metropt3.csv');bad=raw.head(100).copy();bad.loc[1,'TP3']=np.nan;bad.loc[2,'COMP']=7;bad.loc[3,'timestamp']=bad.loc[2,'timestamp'];bad.loc[4,'TP2']=100;results['bad_checks']=checks(bad);bad.to_csv(R/'corrupt.csv',index=False)
 batches=[];context=raw.iloc[:910168].tail(300).copy();prepared=[]
 for i in range(4):
  start=time.perf_counter();d=raw.iloc[910168+i*151695:910168+(i+1)*151695].copy();quality=checks(d);a=pp.features(pd.concat([context,d],ignore_index=True));a=a.loc[pd.Timestamp(d.timestamp.iloc[0]):];end=pd.Timestamp(d.timestamp.iloc[-1]);yy,v=pp.label(a,end);prob=model.predict_proba(a)[:,1];m=metrics(yy.loc[v],prob[v],threshold);ps={f:psi(x.loc[final,f],a[f]) for f in top};row=dict(batch=i+1,start=d.timestamp.iloc[0],end=str(end),raw_n=len(d),features_n=len(a),labelled_n=int(v.sum()),quality=quality,metrics=m,psi=ps,max_psi=max(ps.values()),risk_share=float((prob>=threshold).mean()),mean_tp3=float(a.TP3.mean()),load_share=float(a.DV_eletric.mean()),low_pressure_share=float((a.TP3<7).mean()),seconds=time.perf_counter()-start,events=eventstats(a.loc[v].index,yy.loc[v],prob[v],threshold));batches.append(row);a['target']=yy;a['mature']=v;a['score']=prob;a.to_csv(R/f'batch_{i+1:02}.csv');context=d.tail(300);prepared.append(a);print('batch',i+1,row['metrics'],flush=True)
 results['batches']=batches;results['model_sha256']=hashlib.sha256((ROOT/'stage3/results/model_v1.joblib').read_bytes()).hexdigest();results['decision']='Только теневой учебный режим; автоматические эксплуатационные решения запрещены';dump(R/'evaluation.json',results)
 fig,ax=plt.subplots(1,2,figsize=(9,3.3));ax[0].plot(range(1,5),[b['metrics']['ap'] if b['metrics']['positive'] else np.nan for b in batches],'o-');ax[0].set(xlabel='Порция',ylabel='AP (только при наличии класса 1)');ax[1].plot(range(1,5),[b['max_psi'] for b in batches],'o-');ax[1].axhline(.25,ls='--',color='gray');ax[1].set(xlabel='Порция',ylabel='Максимальный PSI');savefig('batches')
 # Candidate is trained only on mature historical data up to the end of batch 1; batch 2 is a future evaluation.
 all1=pd.concat([x.loc[final],prepared[0].loc[prepared[0].mature,cols]]);lab1=pd.concat([y.loc[final],prepared[0].loc[prepared[0].mature,'target']]);candidate=clone(model).fit(all1,lab1);b2=prepared[1];ok=b2.mature;cp=candidate.predict_proba(b2.loc[ok,cols])[:,1];results['retrain']={'train_n':len(all1),'train_end':str(all1.index.max()),'evaluation_batch':2,'candidate':metrics(b2.loc[ok,'target'],cp,threshold),'champion':batches[1]['metrics'],'promote':False,'reason':'Недостаточно независимых событий и не выполнены условия приемки; действующая версия сохранена'};joblib.dump(candidate,R/'model_candidate.joblib');dump(R/'evaluation.json',results)
 shutil.copy(ROOT/'stage3/results/model_v1.joblib',P/'model_v1.joblib');shutil.copy(ROOT/'stage3/results/summary.json',R/'pr3_summary.json');shutil.copy(ROOT/'stage3/results/experiments.csv',R/'pr3_experiments.csv');print('DONE',threshold,results['test'],results['ci'],flush=True)
