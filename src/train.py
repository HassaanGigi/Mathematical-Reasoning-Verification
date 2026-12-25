# 1. Setup (Colab: Runtime > Change runtime type > GPU, and upload prm800k-main.zip to /content)
import os, subprocess, sys
SMOKE = int(os.environ.get('SMOKE', '0'))
if not SMOKE:
    subprocess.run('apt-get install -y -qq openjdk-17-jdk-headless > /dev/null', shell=True, check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyspark==3.5.3', 'lightgbm'], check=True)
    os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'
import json, random, zipfile, time, shutil, collections, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from pyspark import SparkContext
from pyspark.sql import SparkSession, functions as F

ZIP_PATH = os.environ.get('ZIP_PATH', '/content/prm800k-main.zip')
OUT = os.environ.get('OUT', '/content/results_v2'); os.makedirs(OUT, exist_ok=True)
N_TRAIN, N_VAL, N_TEST = (600, 200, 200) if SMOKE else (30000, 3000, 10000)
EPOCHS, L = (1, 64) if SMOKE else (8, 256)
random.seed(42); np.random.seed(42); torch.manual_seed(42)

def start_spark(packages):
    b = SparkSession.builder.appName('prm800k').master('local[*]').config('spark.driver.memory', '2g' if SMOKE else '8g')
    if packages: b = b.config('spark.jars.packages', packages)
    return b.getOrCreate()
HAS_SYNAPSE = False
try:
    if SMOKE: raise RuntimeError('skip SynapseML in smoke test')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'synapseml==1.0.4'], check=True)
    spark = start_spark('com.microsoft.azure:synapseml_2.12:1.0.4')
    from synapse.ml.lightgbm import LightGBMClassifier
    HAS_SYNAPSE = True
except Exception as e:
    print('SynapseML unavailable, LightGBM will run inside a Spark task:', e)
    SparkContext._gateway = None; SparkContext._jvm = None
    spark = start_spark(None)

# 2. Data: drop screening records and duplicates, split by problem
problems = collections.defaultdict(dict)
z = zipfile.ZipFile(ZIP_PATH)
for split in ['train', 'test']:
    for phase in [1, 2]:
        name = [n for n in z.namelist() if n.endswith(f'/data/phase{phase}_{split}.jsonl')][0]
        with z.open(name) as f:
            for line in f:
                d = json.loads(line)
                if d.get('is_quality_control_question') or d.get('is_initial_screening_question'): continue
                q = ' '.join(d['question']['problem'].split()); prev = []
                for s in d['label']['steps']:
                    comps = s.get('completions') or []
                    for a in comps:
                        r, t = a.get('rating'), a.get('text')
                        if r not in (-1, 0, 1) or not t or a.get('flagged'): continue
                        key = hashlib.md5(('\x00'.join(prev) + '\x01' + t).encode()).digest()
                        problems[q][key] = (tuple(prev), t, r)
                    k = s.get('chosen_completion')
                    nxt = comps[k] if isinstance(k, int) and 0 <= k < len(comps) else s.get('human_completion')
                    nxt = nxt.get('text') if isinstance(nxt, dict) else nxt
                    if not nxt: break
                    prev.append(nxt)
names = sorted(problems); random.Random(42).shuffle(names)
a, b = int(.70 * len(names)), int(.82 * len(names))
class_counts = collections.Counter(v[2] for p in problems.values() for v in p.values())
def sample(ps, cap):
    keys = [(q, k) for q in ps for k in problems[q]]
    keys = random.Random(42).sample(keys, min(cap, len(keys)))
    rows = []
    for q, k in keys:
        prev, t, r = problems[q][k]; prefix = ' '.join(prev)
        rows.append((q, prefix, t, f'{q} [STEP] {prefix} [CANDIDATE] {t}', r + 1))
    return pd.DataFrame(rows, columns=['question', 'prefix', 'candidate', 'text', 'label'])
data = {'train': sample(names[:a], N_TRAIN), 'val': sample(names[a:b], N_VAL), 'test': sample(names[b:], N_TEST)}
counts = data['train'].label.value_counts().to_dict()
weights = [len(data['train']) / (3 * counts[c]) for c in range(3)]
for df in data.values(): df['weight'] = df.label.map(dict(enumerate(weights)))
summary = {'unique_problems': len(names), 'candidates': sum(class_counts.values()), 'class_distribution': dict(class_counts),
           **{f'{k}_size': len(v) for k, v in data.items()}}
print(summary)
json.dump(summary, open(f'{OUT}/dataset_summary.json', 'w'), indent=2)

# 3. Evaluation
results = []; preds = data['test'][['question', 'prefix', 'candidate', 'label']].copy()
def record(model, config, y, p, train_s, infer_s):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    results.append(dict(model=model, configuration=config, accuracy=accuracy_score(y, p), macro_precision=pr.mean(),
        macro_recall=rc.mean(), macro_f1=f1.mean(), incorrect_precision=pr[0], incorrect_recall=rc[0],
        train_time_sec=train_s, inference_time_sec=infer_s, confusion_matrix=confusion_matrix(y, p, labels=[0, 1, 2]).tolist()))
    print(f'{model} [{config}] macro F1={f1.mean():.4f} incorrect recall={rc[0]:.3f}')
    pd.DataFrame(results).to_csv(f'{OUT}/metrics.csv', index=False)
majority = data['train'].label.mode()[0]
record('Majority class', 'Baseline', data['test'].label, np.full(len(data['test']), majority), 0, 0)

# 4. PySpark TF-IDF, PCA and four classical models (all class weighted)
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, HashingTF, IDF, PCA
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier, OneVsRest
from pyspark.ml.functions import vector_to_array
def to_spark(df):
    d = df[['text', 'label', 'weight']].copy(); d['id'] = np.arange(len(d))
    return spark.createDataFrame(d).repartition(8)
pipe = Pipeline(stages=[Tokenizer(inputCol='text', outputCol='words'), HashingTF(inputCol='words', outputCol='tf', numFeatures=2000),
                        IDF(inputCol='tf', outputCol='features')]).fit(to_spark(data['train']))
tr = pipe.transform(to_spark(data['train'])).select('id', 'label', 'weight', 'features').cache()
te = pipe.transform(to_spark(data['test'])).select('id', 'label', 'weight', 'features').cache()
tr.count(); te.count()
t = time.time(); pca = PCA(k=64, inputCol='features', outputCol='pca').fit(tr)
tr_p = pca.transform(tr).select('id', 'label', 'weight', F.col('pca').alias('features')).cache(); tr_p.count()
te_p = pca.transform(te).select('id', 'label', 'weight', F.col('pca').alias('features')).cache(); te_p.count()
pca_sec = time.time() - t; variance = float(sum(pca.explainedVariance))
print('PCA seconds', pca_sec, 'variance retained', variance)

def spark_models():
    kw = dict(featuresCol='features', labelCol='label', weightCol='weight')
    m = {'Logistic Regression': LogisticRegression(**kw, maxIter=50, regParam=0.01),
         'Random Forest': RandomForestClassifier(**kw, numTrees=10 if SMOKE else 60, maxDepth=5 if SMOKE else 10, seed=42),
         'Gradient Boosting': OneVsRest(**kw, classifier=GBTClassifier(**kw, maxIter=3 if SMOKE else 20, maxDepth=4, seed=42))}
    if HAS_SYNAPSE:
        m['LightGBM'] = LightGBMClassifier(**kw, objective='multiclass', numIterations=100, numLeaves=31)
    return m

def lightgbm_in_spark(train_df, test_df):
    path = f'{OUT}/lightgbm.txt'; rounds = 10 if SMOKE else 100
    arr = lambda d: d.select('id', 'label', 'weight', vector_to_array('features').alias('x'))
    def fit(batches):
        import lightgbm as lgb
        d = pd.concat(list(batches)).sort_values('id')
        lgb.train(dict(objective='multiclass', num_class=3, num_leaves=31, seed=42, verbosity=-1),
                  lgb.Dataset(np.vstack(d.x.to_numpy()), d.label, weight=d.weight), rounds).save_model(path)
        yield pd.DataFrame({'n': [len(d)]})
    t = time.time(); arr(train_df).coalesce(1).mapInPandas(fit, 'n long').collect(); train_s = time.time() - t
    def predict(batches):
        import lightgbm as lgb
        m = lgb.Booster(model_file=path)
        for d in batches:
            yield pd.DataFrame({'id': d.id, 'prediction': m.predict(np.vstack(d.x.to_numpy())).argmax(1)})
    t = time.time(); out = arr(test_df).mapInPandas(predict, 'id long, prediction long').toPandas()
    return out, train_s, time.time() - t

for config, (a_df, b_df) in {'TF-IDF': (tr, te), 'PCA 64': (tr_p, te_p)}.items():
    for name in ['Logistic Regression', 'Random Forest', 'Gradient Boosting', 'LightGBM']:
        models = spark_models()
        if name in models:
            t = time.time(); m = models[name].fit(a_df); train_s = time.time() - t
            t = time.time(); out = m.transform(b_df).select('id', 'prediction').toPandas(); infer_s = time.time() - t
        else:
            out, train_s, infer_s = lightgbm_in_spark(a_df, b_df)
        p = out.sort_values('id').prediction.astype(int).to_numpy()
        preds[f'{name} [{config}]'] = p
        record(name, config, data['test'].label, p, train_s, infer_s)

# 5. Neural models: the candidate step is always kept
tok = lambda s: s.lower().split()
freq = collections.Counter(w for c in ['question', 'prefix', 'candidate'] for s in data['train'][c] for w in tok(s))
vocab = {w: i + 5 for i, (w, _) in enumerate(freq.most_common(30000))}
def encode(df):
    X = torch.zeros(len(df), L, dtype=torch.long)
    for i, (q, p, c) in enumerate(zip(df.question, df.prefix, df.candidate)):
        ids = lambda s: [vocab.get(w, 1) for w in tok(s)]
        c_ids = ids(c)[:L // 2]; q_ids = ids(q)[:L // 4]
        room = L - len(c_ids) - len(q_ids) - 3
        p_ids = ids(p)[-room:] if room > 0 else []
        row = [2] + q_ids + [3] + p_ids + [4] + c_ids
        X[i, :len(row)] = torch.tensor(row)
    return X, torch.tensor(df.label.to_numpy(), dtype=torch.long)
enc = {k: encode(v) for k, v in data.items()}
device = 'cuda' if torch.cuda.is_available() else 'cpu'
V = len(vocab) + 5

class Net(nn.Module):
    def __init__(self, kind, D=128):
        super().__init__(); self.kind = kind
        self.emb = nn.Embedding(V, D, padding_idx=0); self.pos = nn.Embedding(L, D)
        self.drop = nn.Dropout(.2)
        layer = lambda: nn.TransformerEncoderLayer(D, 4, 256, dropout=.1, batch_first=True)
        if kind == 'LSTM': self.net = nn.LSTM(D, D, batch_first=True, bidirectional=True)
        elif kind == 'CNN': self.net = nn.ModuleList([nn.Conv1d(D, D, k, padding=k // 2) for k in (3, 5, 7)])
        else: self.net = nn.TransformerEncoder(layer(), 2, enable_nested_tensor=False)
        if kind == 'Encoder-Decoder Transformer':
            self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, 4, 256, batch_first=True), 2)
            self.query = nn.Parameter(torch.randn(1, 1, D))
        self.head = nn.Linear({'LSTM': 2 * D, 'CNN': 3 * D}.get(kind, D), 3)
    def forward(self, x):
        pad = x.eq(0); n = (~pad).sum(1); i = torch.arange(len(x), device=x.device)
        z = self.drop(self.emb(x))
        if self.kind == 'LSTM':
            packed = nn.utils.rnn.pack_padded_sequence(z, n.cpu(), batch_first=True, enforce_sorted=False)
            h = self.net(packed)[1][0]; h = torch.cat([h[0], h[1]], 1)
        elif self.kind == 'CNN':
            h = torch.cat([c(z.transpose(1, 2)).relu().masked_fill(pad[:, None], 0).amax(2) for c in self.net], 1)
        else:
            z = z + self.pos(torch.arange(x.size(1), device=x.device))
            causal = torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1) if self.kind == 'Decoder-only Transformer' else None
            z = self.net(z, mask=causal, src_key_padding_mask=pad)
            if self.kind == 'Decoder-only Transformer': h = z[i, n - 1]
            elif self.kind == 'Encoder-only Transformer': h = z.masked_fill(pad[..., None], 0).sum(1) / n[:, None]
            else: h = self.dec(self.query.expand(len(x), -1, -1), z, memory_key_padding_mask=pad)[:, 0]
        return self.head(self.drop(h))

def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + 128].to(device)).argmax(1).cpu() for i in range(0, len(X), 128)]).numpy()

for kind in ['LSTM', 'CNN', 'Encoder-only Transformer', 'Decoder-only Transformer', 'Encoder-Decoder Transformer']:
    torch.manual_seed(42); model = Net(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if kind in ('LSTM', 'CNN') else 3e-4)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    X, y = enc['train']; best, state, t = -1, None, time.time()
    for epoch in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(X)).split(64):
            opt.zero_grad(); loss_fn(model(X[idx].to(device)), y[idx].to(device)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        f1 = precision_recall_fscore_support(enc['val'][1], predict(model, enc['val'][0]), average='macro', zero_division=0)[2]
        print(kind, 'epoch', epoch + 1, 'val macro F1', round(f1, 4))
        if f1 > best: best, state = f1, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.time() - t; model.load_state_dict(state)
    t = time.time(); p = predict(model, enc['test'][0]); infer_s = time.time() - t
    preds[kind] = p; record(kind, 'Tokens', data['test'].label, p, train_s, infer_s)

# 6. Save everything
res = pd.DataFrame(results)
preds.to_csv(f'{OUT}/predictions.csv', index=False)
json.dump(results, open(f'{OUT}/metrics.json', 'w'), indent=2)
red = res[res.configuration == 'TF-IDF'].merge(res[res.configuration == 'PCA 64'], on='model', suffixes=('_before', '_after'))
red['pca_time_sec'] = pca_sec; red['explained_variance'] = variance
red.to_csv(f'{OUT}/dimensionality_reduction.csv', index=False)
json.dump(dict(train=N_TRAIN, val=N_VAL, test=N_TEST, max_length=L, epochs=EPOCHS, class_weights=weights,
               lightgbm='SynapseML' if HAS_SYNAPSE else 'LightGBM inside a Spark task'), open(f'{OUT}/settings.json', 'w'), indent=2)
for metric in ['macro_f1', 'accuracy', 'incorrect_recall', 'train_time_sec']:
    res.pivot(index='model', columns='configuration', values=metric).plot.barh(figsize=(10, 6))
    plt.title(metric); plt.tight_layout(); plt.savefig(f'{OUT}/{metric}.png', dpi=150); plt.show()
shutil.make_archive(OUT, 'zip', OUT)
print('Done:', OUT + '.zip')
try:
    from google.colab import files; files.download(OUT + '.zip')
except Exception: pass