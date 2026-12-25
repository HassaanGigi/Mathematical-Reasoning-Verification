import zipfile,json,collections,random,time,csv
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
from lightgbm import LGBMClassifier
z=zipfile.ZipFile('/mnt/data/prm800k-main(1).zip'); rng=random.Random(42); samples={}; counts={}; problems={}
for split in ['train','test']:
 rows=[]; n=0; c=collections.Counter(); p=set(); cap=6000 if split=='train' else 1500
 for phase in [1,2]:
  with z.open(f'prm800k-main/prm800k/data/phase{phase}_{split}.jsonl') as f:
   for line in f:
    d=json.loads(line); q=d['question']['problem']; p.add(q); prev=[]
    for s in d['label']['steps']:
     for a in s.get('completions') or []:
      r=a.get('rating'); t=a.get('text');
      if r not in [-1,0,1] or not t: continue
      c[r]+=1; n+=1; item=(q+' [STEP] '+' '.join(prev)+' [CANDIDATE] '+t,r,q)
      if len(rows)<cap: rows.append(item)
      else:
       j=rng.randrange(n)
       if j<cap: rows[j]=item
     k=s.get('chosen_completion'); aa=s.get('completions') or []
     if k is not None and k<len(aa): prev.append(aa[k]['text'])
     elif s.get('human_completion'): prev.append(s['human_completion']['text'] if isinstance(s['human_completion'],dict) else s['human_completion'])
 counts[split]=dict(c); problems[split]=p; samples[split]=rows
 print(split,n,c,len(p),flush=True)
train=samples['train']; test=[r for r in samples['test'] if r[2] not in problems['train']]; print('overlap',len(problems['train']&problems['test']),'sample',len(train),len(test),flush=True)
v=TfidfVectorizer(max_features=2000,ngram_range=(1,2),min_df=2); X=v.fit_transform([r[0] for r in train]); T=v.transform([r[0] for r in test]); y=[r[1] for r in train]; yt=[r[1] for r in test]; sv=TruncatedSVD(n_components=64,random_state=42); A=sv.fit_transform(X); B=sv.transform(T)
results=[]
for mode,x,t in [('TF-IDF',X,T),('SVD-64',A,B)]:
 for name,m in [('Logistic regression',LogisticRegression(max_iter=300)),('Random forest',RandomForestClassifier(n_estimators=30,max_depth=12,n_jobs=2,random_state=42)),('Gradient boosting',GradientBoostingClassifier(n_estimators=15,max_depth=2,random_state=42)),('LightGBM',LGBMClassifier(n_estimators=30,n_jobs=2,verbosity=-1,random_state=42))]:
  start=time.monotonic(); m.fit(x,y); sec=time.monotonic()-start; pred=m.predict(t); p,r,f,_=precision_recall_fscore_support(yt,pred,average='macro',zero_division=0); row=dict(model=name,features=mode,accuracy=accuracy_score(yt,pred),precision=p,recall=r,f1=f,seconds=sec); results.append(row); print(row,flush=True)
  with open('/mnt/data/prm_results.json','w') as out: json.dump(dict(counts=counts,problem_counts={k:len(v) for k,v in problems.items()},overlap=len(problems['train']&problems['test']),train=len(train),test=len(test),sample_train=dict(collections.Counter(y)),sample_test=dict(collections.Counter(yt)),variance=float(sv.explained_variance_ratio_.sum()),results=results),out,indent=2)
