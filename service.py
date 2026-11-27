"""Local batch service; run from this directory. No machine control."""
from pathlib import Path
import argparse,json,sqlite3,hashlib,time,shutil,os,sys
import numpy as np,pandas as pd,joblib
import pipeline as pp
BASE=Path(__file__).resolve().parent
DB=BASE/'store/history.sqlite'
EVENTS=pp.EVENTS+[('2020-07-15 14:30','2020-07-15 19:00')]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def connect():
 DB.parent.mkdir(parents=True,exist_ok=True);c=sqlite3.connect(DB,timeout=60);c.row_factory=sqlite3.Row
 c.executescript('CREATE TABLE IF NOT EXISTS batches(id TEXT PRIMARY KEY,hash TEXT UNIQUE,end TEXT,model TEXT,kpi TEXT);CREATE TABLE IF NOT EXISTS predictions(batch TEXT,time TEXT,score REAL,model TEXT,PRIMARY KEY(batch,time));CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY,action TEXT,payload TEXT);CREATE TABLE IF NOT EXISTS labels(version TEXT,batch TEXT,metrics TEXT,PRIMARY KEY(version,batch));');return c
def audit(action,payload):
 with connect() as c:c.execute('INSERT INTO audit(action,payload) VALUES(?,?)',(action,json.dumps(payload,ensure_ascii=False,default=str)))
def quality(d):
 cols=['timestamp']+pp.AN+pp.DI;t=pd.to_datetime(d.get('timestamp',pd.Series([],dtype=str)),errors='coerce');a=d.reindex(columns=pp.AN+pp.DI).apply(pd.to_numeric,errors='coerce');pr=['TP2','TP3','H1','DV_pressure','Reservoirs']
 return dict(schema=set(cols)<=set(d),nonempty=len(d)>0,timestamp=bool(len(t) and t.notna().all()),ordered=bool(t.is_monotonic_increasing),unique=not bool(t.duplicated().any()),finite=bool(np.isfinite(a.to_numpy()).all()),digital=bool(d.reindex(columns=pp.DI).isin([0,1]).all().all()),pressure=bool(a[pr].ge(-.1).all().all() and a[pr].le(20).all().all()),current=bool(a.Motor_current.between(0,20).all()),temperature=bool(a.Oil_temperature.between(-20,120).all()))
def active():
 p=BASE/'store/active.json'
 return json.loads(p.read_text()) if p.exists() else {'path':'model_v1.joblib','version':'v1'}
def metrics(y,p,t):
 from sklearn.metrics import roc_auc_score,average_precision_score,recall_score
 return dict(auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,ap=float(average_precision_score(y,p)) if sum(y) else None,recall=float(recall_score(y,p>=t)) if sum(y) else None,n=len(y),positive=int(sum(y)))
def psi(a,b):
 e=np.unique(np.r_[-np.inf,np.quantile(a,np.arange(.1,1,.1)),np.inf]);p=np.histogram(a,e)[0]+.5;q=np.histogram(b,e)[0]+.5;p=p/p.sum();q=q/q.sum();return float(sum((q-p)*np.log(q/p)))
def count_episodes(index,alarm,previous=None):
 series=pd.Series(np.asarray(alarm,dtype=bool),index=pd.DatetimeIndex(index))
 if previous is not None:series=pd.concat([previous,series]).sort_index()
 segments=series.index.to_series().diff().gt(pd.Timedelta('60s')).cumsum()
 signals=series.loc[series];groups=segments.loc[signals.index]
 starts=signals.index.to_series().diff().gt(pd.Timedelta('10min'))|groups.ne(groups.shift())
 return int(starts.loc[starts.index>=pd.Timestamp(index[0])].sum())
def update(path,batch_id,context=None,expected_hash=None):
 started=time.perf_counter();path=Path(path);sha=digest(path)
 if expected_hash is not None and sha!=expected_hash:audit('hash_rejected',{'id':batch_id});raise ValueError('Hash mismatch')
 with connect() as c:
  old=c.execute('SELECT * FROM batches WHERE id=? OR hash=?',(batch_id,sha)).fetchone()
 if old:
  if old['id']==batch_id and old['hash']==sha:audit('duplicate',{'id':batch_id});return {'status':'duplicate','kpi':json.loads(old['kpi'])}
  audit('conflict',{'id':batch_id});raise ValueError('Batch ID/hash conflict')
 d=pd.read_csv(path);q=quality(d)
 if not all(q.values()):
  dst=BASE/'store/quarantine';dst.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dst/(sha+'.csv'));audit('rejected',{'id':batch_id,'quality':q});return {'status':'rejected','quality':q}
 start=pd.Timestamp(d.timestamp.iloc[0]);end=pd.Timestamp(d.timestamp.iloc[-1]);version=active();model=joblib.load(BASE/version['path']);protocol=json.loads((BASE/'results/protocol.json').read_text());threshold=protocol['threshold']
 with connect() as c:last=c.execute('SELECT * FROM batches ORDER BY end DESC LIMIT 1').fetchone()
 if last and start<=pd.Timestamp(last['end']):audit('order_rejected',{'id':batch_id});raise ValueError('Out of order')
 if last:
  prev=BASE/'store/raw'/f"{last['hash']}.csv";past=pd.read_csv(prev).tail(300)
 elif context:past=pd.read_csv(context).tail(300)
 else:past=d.iloc[:0]
 past=past[pd.to_datetime(past.timestamp)<start];a=pp.features(pd.concat([past,d],ignore_index=True)).loc[start:]
 if a.empty:audit('insufficient_history',{'id':batch_id});return {'status':'insufficient_history'}
 prob=model.predict_proba(a)[:,1];ref=pd.read_csv(BASE/'results/reference.csv');mon={f:psi(ref[f],a[f]) for f in ref};kpi={'batch':batch_id,'end':str(end),'rows':len(d),'features':len(a),'coverage':len(a)/(max(1,(end-start).total_seconds()/60)),'mean_tp3':float(a.TP3.mean()),'low_pressure_share':float((a.TP3<7).mean()),'load_share':float(a.DV_eletric.mean()),'risk_share':float((prob>=threshold).mean()),'mean_score':float(prob.mean()),'model':version['version'],'quality':q,'psi':mon,'max_psi':max(mon.values()),'mode':'shadow','seconds':time.perf_counter()-started}
 kpi['coverage']=len(a)/pd.to_datetime(d.timestamp).dt.floor('min').nunique()
 kpi['accepted_rows']=len(d);kpi['rejection_share']=0.0
 with connect() as c:tail=c.execute('SELECT time,score FROM predictions WHERE time>=? ORDER BY time',(str(a.index[0]-pd.Timedelta('10min')),)).fetchall()
 previous=pd.Series([q['score']>=threshold for q in tail],index=pd.DatetimeIndex([q['time'] for q in tail]),dtype=bool)
 kpi['alert_episodes']=count_episodes(a.index,prob>=threshold,previous)
 kpi['warnings']=['Модель не прошла приемку: только теневой режим']+(['Дрейф данных PSI ≥ 0,25: требуется анализ и обучение кандидата'] if kpi['max_psi']>=.25 else [])
 raw=BASE/'store/raw';raw.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,raw/(sha+'.csv'))
 with connect() as c:
  c.execute('BEGIN IMMEDIATE');c.execute('INSERT INTO batches VALUES(?,?,?,?,?)',(batch_id,sha,str(end),version['version'],json.dumps(kpi,ensure_ascii=False)));c.executemany('INSERT INTO predictions VALUES(?,?,?,?)',[(batch_id,str(t),float(v),version['version']) for t,v in zip(a.index,prob)]);c.execute('INSERT INTO audit(action,payload) VALUES(?,?)',('accepted',json.dumps({'id':batch_id,'input_hash':sha,'model_hash':digest(BASE/version['path']),'code_hash':digest(__file__),'pipeline_hash':digest(BASE/'pipeline.py'),'protocol_hash':digest(BASE/'results/protocol.json')},ensure_ascii=False)))
 return {'status':'accepted','kpi':kpi}
def relabel(batch_id,events,version):
 # Versioned retrospective review; no model fitting and no overwrite of former labels.
 with connect() as c:
  b=c.execute('SELECT * FROM batches WHERE id=?',(batch_id,)).fetchone();rows=c.execute('SELECT time,score FROM predictions WHERE batch=? ORDER BY time',(batch_id,)).fetchall()
 if not b:raise ValueError('Unknown batch')
 idx=pd.DatetimeIndex([r['time'] for r in rows]);y=np.zeros(len(idx),dtype=int);valid=idx<=pd.Timestamp(b['end'])-pd.Timedelta('24h')
 for a,z in events:
  a,z=pd.Timestamp(a),pd.Timestamp(z);y[(idx>=a-pd.Timedelta('24h'))&(idx<a)]=1;valid &= ~((idx>=a)&(idx<=z))
 p=np.array([r['score'] for r in rows]);t=json.loads((BASE/'results/protocol.json').read_text())['threshold'];m=metrics(y[valid],p[valid],t)
 with connect() as c:c.execute('INSERT OR IGNORE INTO labels VALUES(?,?,?)',(version,batch_id,json.dumps(m)));c.execute('INSERT INTO audit(action,payload) VALUES(?,?)',('labels',json.dumps({'version':version,'batch':batch_id,'events':events})))
 warnings=[]
 if m['auc'] is not None and m['auc']<.7:warnings.append('ROC-AUC below acceptance')
 if m['positive'] and (m['ap']<1.5*m['positive']/m['n'] or m['recall']<.7):warnings.append('AP lift or recall below acceptance')
 audit('quality_monitor',{'batch':batch_id,'version':version,'warnings':warnings,'requires_candidate_review':bool(warnings)})
 return m
def switch_model(path,version,demo=False):
 path=Path(path);joblib.load(BASE/path);state=BASE/'store/active.json';previous=active();payload={'path':str(path),'version':version,'previous':previous,'demo':demo};temp=state.with_suffix('.tmp');temp.write_text(json.dumps(payload));os.replace(temp,state);audit('switch',payload);return payload
def rollback():
 a=active();b=a.get('previous',{'path':'model_v1.joblib','version':'v1'});return switch_model(b['path'],b['version'],demo=True)
def train_candidate():
 from sklearn.base import clone
 initial=pd.read_csv(BASE/'results/training_initial.csv',index_col=0,parse_dates=True)
 new=pd.read_csv(BASE/'results/batch_01.csv',index_col=0,parse_dates=True)
 cols=pp.AN+pp.DI+pp.NEW
 train=pd.concat([initial,new.loc[new.mature,cols+['target']]])
 candidate=clone(joblib.load(BASE/'model_v1.joblib')).fit(train[cols],train.target)
 joblib.dump(candidate,BASE/'results/model_candidate.joblib')
 test=pd.read_csv(BASE/'results/batch_02.csv',index_col=0,parse_dates=True);test=test.loc[test.mature]
 threshold=json.loads((BASE/'results/protocol.json').read_text())['threshold']
 champion=joblib.load(BASE/'model_v1.joblib')
 cm=metrics(test.target,candidate.predict_proba(test[cols])[:,1],threshold)
 old=metrics(test.target,champion.predict_proba(test[cols])[:,1],threshold)
 accepted=bool(cm['auc'] is not None and cm['auc']>=.7 and cm['ap']>=1.5*test.target.mean() and cm['recall']>=.7 and cm['ap']>old['ap'])
 decision={'train_n':len(train),'train_end':str(train.index.max()),'candidate':cm,'champion':old,'accepted':accepted,'evaluation':'batch_02; retrospective replay','independent_events':1}
 # One independent evaluation event never permits automatic operational promotion.
 decision['promote']=False
 audit('candidate_evaluated',decision);(BASE/'results/retraining.json').write_text(json.dumps(decision,indent=2));return decision
def latest():
 with connect() as c:rows=c.execute('SELECT kpi FROM batches ORDER BY end').fetchall()
 return [json.loads(r[0]) for r in rows]
def dashboard():
 import html
 h=latest();last=h[-1] if h else {};labels=[]
 with connect() as c:labels=[dict(r) for r in c.execute('SELECT * FROM labels')];actions=[dict(r) for r in c.execute('SELECT time,score FROM predictions ORDER BY score DESC LIMIT 8')]
 cards=''.join(f'<div class="card"><b>{name}</b><strong>{last.get(k,0):.3f}</strong><span>Изменение: {last.get(k,0)-(h[-2].get(k,0) if len(h)>1 else 0):+.3f}</span></div>' for k,name in [('risk_share','Доля высокого риска'),('alert_episodes','Эпизоды предупреждения'),('accepted_rows','Принятые наблюдения'),('coverage','Покрытие окнами'),('rejection_share','Отбраковка строк')])
 with connect() as c:last_attempt=c.execute("SELECT action,payload FROM audit WHERE action IN ('accepted','duplicate','rejected','conflict','hash_rejected','order_rejected') ORDER BY seq DESC LIMIT 1").fetchone()
 if last_attempt and last_attempt['action']=='rejected':last['warnings']=last.get('warnings',[])+['Последняя попытка обновления отклонена; показаны прежние KPI']
 def chart(key,title):
  vals=[a[key] for a in h];mx=max(vals+[.001]);points=' '.join(f'{40+i*170},{160-v/mx*125}' for i,v in enumerate(vals));return f'<div class="plot"><h3>{title}</h3><svg viewBox="0 0 620 190"><polyline points="{points}" fill="none" stroke="#286282" stroke-width="3"/>'+''.join(f'<text x="{40+i*170}" y="185">Порция {i+1}: {v:.3f}</text>' for i,v in enumerate(vals))+'</svg></div>'
 return '<!doctype html><html lang="ru"><meta charset="utf-8"><style>body{font:16px Arial;background:#f4f6f8;color:#203545;margin:30px}h1{font-size:28px}.cards{display:flex;gap:12px}.card,.plot,section{background:white;padding:18px;border-radius:8px;margin-bottom:16px}.card{flex:1}strong,span{display:block;margin-top:12px}strong{font-size:26px}.warn{background:#fff0d3;padding:14px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccd;padding:8px;text-align:left}.plots{display:flex;gap:16px}.plot{width:50%}svg{width:100%}small{color:#567}</style><h1>MetroPT — контроль состояния компрессора</h1><p>Историческое воспроизведение · агрегат 1 · теневой режим</p><p class="warn">'+html.escape(' | '.join(last.get('warnings',[])))+'</p><p>Последние данные: '+str(last.get('end','нет'))+' · модель '+str(last.get('model','v1'))+' · принятых порций '+str(len(h))+'</p><div class="cards">'+cards+'</div><div class="plots">'+chart('mean_tp3','Давление по порциям')+chart('max_psi','Дрейф данных PSI')+'</div><section><h3>Качество данных и модели</h3><p>Проверки импорта: '+str(sum(last.get('quality',{}).values()))+'/10 · покрытие минут: '+f"{last.get('coverage',0):.1%}"+'</p><table><tr><th>Порция</th><th>Зрелых меток</th><th>AP</th><th>ROC-AUC</th><th>Полнота</th></tr>'+''.join('<tr><td>'+r['batch']+'</td>'+''.join('<td>'+('не определено' if m is None else f'{m:.4f}' if isinstance(m,float) else str(m))+'</td>' for m in [json.loads(r['metrics'])[k] for k in ['n','ap','auc','recall']])+'</tr>' for r in labels)+'</table></section><section><h3>Объекты для ручной проверки по баллу модели</h3><p>Баллы не являются разрешением на эксплуатацию. Автоматические тревоги отключены.</p><table><tr><th>Время</th><th>Балл</th></tr>'+''.join(f"<tr><td>{r['time']}</td><td>{r['score']:.4f}</td></tr>" for r in actions)+'</table></section></html>'
from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,ConfigDict,Field,field_validator
from datetime import datetime
app=FastAPI(title='MetroPT shadow service')
class RiskRequest(BaseModel):
 model_config=ConfigDict(extra='forbid',strict=True)
 asset_id:int=Field(ge=1,le=1)
 at:str
 @field_validator('at')
 @classmethod
 def date(cls,v):
  d=datetime.fromisoformat(v)
  if d.tzinfo is not None:raise ValueError('Dataset uses local naive time')
  return v
def risk(asset_id,at):
 stamp=str(pd.Timestamp(at))
 with connect() as c:r=c.execute('SELECT * FROM predictions WHERE time<=? ORDER BY time DESC LIMIT 1',(stamp,)).fetchone()
 if not r or pd.Timestamp(stamp)-pd.Timestamp(r['time'])>pd.Timedelta('60s'):raise HTTPException(404,'insufficient_history_or_stale')
 return dict(r)|{'asset_id':asset_id,'mode':'shadow','alarm':False}
@app.post('/predict')
def predict(req:RiskRequest):return risk(req.asset_id,req.at)
@app.get('/risk')
def getrisk(asset_id:int=Query(1,ge=1,le=1),at:datetime=Query(...)):
 if at.tzinfo is not None:raise HTTPException(422,'Timezone not supported')
 return risk(asset_id,at)
@app.get('/health')
def health():return {'status':'ok','model':active()['version'],'mode':'shadow','batches':len(latest())}
@app.get('/metrics')
def current():return latest()[-1] if latest() else {}
@app.get('/',response_class=HTMLResponse)
def panel():return dashboard()
if __name__=='__main__':
 a=argparse.ArgumentParser();sub=a.add_subparsers(dest='cmd',required=True);u=sub.add_parser('update');u.add_argument('--file',required=True);u.add_argument('--id',required=True);u.add_argument('--context');u.add_argument('--hash');sub.add_parser('serve');sub.add_parser('train-candidate');r=sub.add_parser('relabel');r.add_argument('--id',required=True);r.add_argument('--events',required=True);r.add_argument('--version',required=True);sub.add_parser('rollback');args=a.parse_args()
 if args.cmd=='update':print(json.dumps(update(args.file,args.id,args.context,args.hash),ensure_ascii=False,indent=2))
 elif args.cmd=='relabel':print(relabel(args.id,json.loads(Path(args.events).read_text()),args.version))
 elif args.cmd=='rollback':print(rollback())
 elif args.cmd=='train-candidate':print(train_candidate())
 else:
  import uvicorn;uvicorn.run(app,host='127.0.0.1',port=8765)

