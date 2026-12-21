import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
import sys,json,time,hashlib,gc,argparse,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import psutil,joblib,sklearn
from sklearn.metrics import f1_score,confusion_matrix,classification_report
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src import runtime
from src.features import build_word_tfidf,build_char_tfidf,build_hybrid_tfidf,build_word2vec,build_fasttext
from src.preprocessing import apply_preprocessing
from src.models import create_classifier
from src.evaluation import compute_detection_metrics,compute_sentiment_metrics
p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
OUT=ROOT/'artifacts/runs'/('extended_optimized_smoke' if a.smoke else 'extended_optimized'); OUT.mkdir(parents=True,exist_ok=True)
runtime.activate_profile('extended_optimized_smoke' if a.smoke else 'extended_optimized')
G=ROOT/'artifacts/runs/gpu_full'; S=ROOT/'data/splits/standard'; D=ROOT/'data/processed/reviews_standard.parquet'
CORE=ROOT/'artifacts/runs/standard'; V=ROOT/'artifacts/runs/gpu_classification/validation_winners.json'
def sha(p):
 with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
 import uuid
 t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
  for attempt in range(20):
   try:
    os.replace(t,p)
    return
   except PermissionError:
    if attempt==19: raise
    time.sleep(min(0.1*(attempt+1),1.0))
 finally:
  if t.exists():
   try: t.unlink()
   except OSError: pass
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def progress(**x):
 x['updated']=time.strftime('%Y-%m-%d %H:%M:%S')
 try:
  write(OUT/'progress.json',x)
 except OSError as e:
  print(f'PROGRESS_WRITE_WARNING: {e}',flush=True)
 print(x,flush=True)
files=[D,V,Path(__file__),G/'review_ids.npy',*S.glob('*_ids.npy'),*CORE.glob('metrics/*.json'),* (ROOT/'src').glob('*.py')]
for name in ('rubert','sbert_ru','sbert_multilingual'): files.append(G/name/'embeddings.npy')
sig={'files':{str(f.relative_to(ROOT)):sha(f) for f in files},'sklearn':sklearn.__version__,'smoke':a.smoke}
if (OUT/'manifest.json').exists(): assert read(OUT/'manifest.json')==sig,'Manifest mismatch'
else: write(OUT/'manifest.json',sig)
df=pd.read_parquet(D).set_index('review_id'); assert df.index.is_unique
ids={s:np.load(S/f'{s}_ids.npy',allow_pickle=False) for s in ('train','val','test')}; allids=np.concatenate(list(ids.values())); assert len(allids)==len(df)==len(set(allids)); assert set(allids)==set(df.index)
for i,s in enumerate(ids):
 for t in list(ids)[i+1:]: assert not set(df.loc[ids[s],'text_hash']) & set(df.loc[ids[t],'text_hash'])
if a.smoke: ids={s:np.random.default_rng(42).choice(v,size=min(len(v),2000),replace=False) for s,v in ids.items()}
gids=pd.Index(np.load(G/'review_ids.npy',allow_pickle=False)); assert gids.is_unique and set(gids)==set(df.index)
tasks=[('detection',x) for x in ('general','food','interior','service')]+[('sentiment',x) for x in ('food','interior','service')]
if a.smoke: tasks=[('detection','food'),('sentiment','food')]
rows=[]
def run(stage,feat,task,aspect,clf,weight,C,X,split='val',fraction=1.,seed=42,solver='core'):
 key=dict(stage=stage,feature=feat,task=task,aspect=aspect,classifier=clf,class_weight=weight,C=C,split=split,fraction=fraction,seed=seed,solver=solver)
 tag=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:20]; folder=OUT/tag; folder.mkdir(exist_ok=True); path=folder/'result.json'
 if path.exists():
  r=read(path); assert all(sha(folder/n)==h for n,h in r['files'].items()); rows.append(r); return r
 if psutil.virtual_memory().available<1.5*1024**3: raise MemoryError('RAM reserve')
 progress(status='TRAINING',completed=len(rows),**key)
 label=f'{aspect}_{"sentiment" if task=="binary" else task}'
 def get(s):
  y=df.loc[ids[s],label].to_numpy(); ix=np.flatnonzero(pd.notna(y)); return ix,y[ix].astype(int)
 ix,y=get('train'); j,z=get(split)
 if fraction<1:
  sub,_=next(StratifiedShuffleSplit(n_splits=1,train_size=fraction,random_state=seed).split(ix,y)); ix,y=ix[sub],y[sub]
 expected={0,1,2} if task=='sentiment' else {0,1}; assert set(y)==set(z)==expected,(key,set(y),set(z))
 if clf=='dummy': model=DummyClassifier(strategy='most_frequent')
 elif clf=='logreg' and solver in ('gpu','optimized_cpu'): model=LogisticRegression(C=C,class_weight=weight,solver='lbfgs',max_iter=2000,tol=1e-6,random_state=seed)
 else: model=create_classifier(clf,C=C,class_weight=weight,random_state=seed)
 start=time.perf_counter()
 with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter('always'); model.fit(X['train'][ix],y)
 fit=time.perf_counter()-start; start=time.perf_counter(); pred=model.predict(X[split][j]); infer=time.perf_counter()-start
 if task=='detection': m=compute_detection_metrics(z,pred,model.decision_function(X[split][j]) if hasattr(model,'decision_function') else None)
 elif task=='sentiment': m=compute_sentiment_metrics(z,pred)
 else: m={'macro_f1':float(f1_score(z,pred,labels=[0,1],average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(z,pred,labels=[0,1]).tolist(),'classification_report':classification_report(z,pred,labels=[0,1],zero_division=0)}
 pd.DataFrame({'review_id':ids[split][j],'y_true':z,'y_pred':pred}).to_csv(folder/'predictions.csv',index=False)
 if split=='test':
  err=pd.DataFrame({'review_id':ids[split][j],'y_true':z,'y_pred':pred}); err=err[err.y_true!=err.y_pred]; err['text']=df.loc[err.review_id,'text'].to_numpy(); err.to_csv(folder/'errors.csv',index=False); joblib.dump(model,folder/'model.joblib')
 r={**key,'status':'COMPLETED','primary_score':m['f1_pos' if task=='detection' else 'macro_f1'],'metrics':m,'n_train':len(y),'n_eval':len(z),'fit_seconds':fit,'predict_seconds':infer,'converged':not any(issubclass(q.category,ConvergenceWarning) for q in w),'files':{f.name:sha(f) for f in folder.iterdir() if f.name!='result.json'}}; write(path,r); rows.append(r); return r

def best(rs):
 valid=[r for r in rs if r['converged']]; assert valid; return max(valid,key=lambda r:r['primary_score'])
def evaluate_feature(feat,X,solver):
 winners=[]
 for task,aspect in tasks:
  candidates=[run('search',feat,task,aspect,c,w,C,X,solver=solver) for c in ('logreg','linearsvc') for w in (None,'balanced') for C in ([1.] if a.smoke else [.5,1.,2.])]
  b=best(candidates); winners.append(b)
  for frac in (.1,.25,.5,.75,1.):
   for seed in ((42,7,123) if frac==.5 and not a.smoke else (42,)):
    run('fixed_feature_curve',feat,task,aspect,b['classifier'],b['class_weight'],b['C'],X,fraction=frac,seed=seed,solver=solver)
 if not a.smoke:
  candidates=[run('general_binary',feat,'binary','general',c,w,1.,X,solver=solver) for c in ('dummy','linearsvc') for w in ((None,) if c=='dummy' else (None,'balanced'))]; winners.append(best(candidates))
 write(OUT/f'{feat}_winners.json',winners)
 # Test only after all choices for this representation have been fixed.
 for b in winners: run('final',feat,b['task'],b['aspect'],b['classifier'],b['class_weight'],b['C'],X,split='test',solver=solver)

with threadpool_limits(limits=2):
 for feat in (['rubert'] if a.smoke else []):
  matrix=np.load(G/feat/'embeddings.npy',mmap_mode='r',allow_pickle=False); X={s:matrix[gids.get_indexer(v)] for s,v in ids.items()}; evaluate_feature(feat,X,'gpu'); del X,matrix; gc.collect()
 if not a.smoke:
  texts=[apply_preprocessing(df.loc[ids[s],'text'].astype(str).tolist(),'P4') for s in ids]
  for feat in ('char_3_6','char_wb_3_6'):
   progress(status='FEATURES',feature=feat,completed=len(rows)); start=time.perf_counter()
   if feat=='word_tfidf': b=build_word_tfidf(*texts)
   elif feat=='hybrid_tfidf': b=build_hybrid_tfidf(build_word_tfidf(*texts),build_char_tfidf(*texts,max_features=60000))
   elif feat=='w2v': b=build_word2vec(*texts)
   elif feat=='fasttext': b=build_fasttext(*texts)
   else: b=build_char_tfidf(*texts,max_features=60000,ngram_range=(3,5) if feat=='char_tfidf' else (3,6),analyzer='char' if feat=='char_3_6' else 'char_wb')
   write(OUT/f'{feat}_features.json',{'seconds':time.perf_counter()-start,'meta':b.meta}); X=dict(zip(ids,(b.X_train,b.X_val,b.X_test))); evaluate_feature(feat,X,'optimized_cpu'); del X,b; gc.collect()
write(OUT/'results.json',rows); pd.DataFrame([{k:v for k,v in r.items() if k not in ('metrics','files')} for r in rows]).to_csv(OUT/'summary.csv',index=False)
progress(status='ALL_COMPLETED',completed=len(rows)); print('EXTENDED_OK',flush=True)

