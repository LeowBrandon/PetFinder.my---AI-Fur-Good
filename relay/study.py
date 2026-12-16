# %% Setup
from pathlib import Path
import json, hashlib, time, tempfile, zipfile, shutil, os, platform, gzip
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
    brier_score_loss, accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_score, recall_score, f1_score)
from threadpoolctl import threadpool_limits
from IPython.display import display
import matplotlib.pyplot as plt

OUT = Path(os.getenv("RELAY_OUT", "/kaggle/working" if Path("/kaggle").exists() else "relay/run"))
OUT.mkdir(parents=True, exist_ok=True)
SEED = 179593
print(platform.python_version(), sklearn.__version__, np.__version__, pd.__version__)

# %% Data
def load_data():
    if os.getenv("ADOPTION_CSV"):
        return pd.read_csv(os.environ["ADOPTION_CSV"])
    root = Path("/kaggle/input")
    for path in sorted(root.rglob("train.csv")):
        if "AdoptionSpeed" in pd.read_csv(path, nrows=0):
            return pd.read_csv(path)
    parts = sorted(Path("source data").glob("petfinder-ai-fur-good.zip.00?"))
    archives = list(root.rglob("*.zip"))
    with tempfile.TemporaryFile() as merged:
        if len(parts) == 6:
            for part in parts:
                with part.open("rb") as f:
                    shutil.copyfileobj(f, merged, 2**20)
            archives.insert(0, merged)
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    if member.endswith("train.csv"):
                        with z.open(member) as f:
                            frame = pd.read_csv(f)
                        if "AdoptionSpeed" in frame:
                            return frame
    raise FileNotFoundError("Attach PetFinder.my AI Fur Good data including adoption train/train.csv")

data = load_data()
assert len(data) == 14993 and data.PetID.is_unique and data.RescuerID.notna().all()
assert data.AdoptionSpeed.isin(range(5)).all()
y = (data.AdoptionSpeed >= 3).to_numpy(dtype=int)
groups = data.RescuerID.to_numpy()
print(len(data), "profiles from", len(set(groups)), "rescuers")
display(pd.crosstab(data.Type.map({1:"Dog",2:"Cat"}), data.AdoptionSpeed, margins=True))
print("Missing names and descriptions", data[["Name","Description"]].isna().sum().to_dict())

# %% Split
def holdout(rows, fraction):
    left, right = next(GroupShuffleSplit(n_splits=1, test_size=fraction,
        random_state=SEED).split(rows, groups=groups[rows]))
    return rows[left], rows[right]

dev, test = holdout(np.arange(len(data)), .2)
train, cal = holdout(dev, .15)
splits = dict(train=train, calibration=cal, test=test)
for a, i in splits.items():
    for b, j in splits.items():
        if a != b:
            assert set(groups[i]).isdisjoint(groups[j])
    print(a, len(i), len(set(groups[i])), "rescuers, long stay rate", round(y[i].mean(),4))
assert len(set(np.concatenate(list(splits.values())))) == len(data)

# %% Features
# Name and description are reduced to presence and length. No IDs or tokens.
X = data[["Type","Age","Gender","MaturitySize","FurLength","Vaccinated","Dewormed",
          "Sterilized","Health","Quantity","Fee","PhotoAmt","VideoAmt"]].copy()
X["mixed"] = data.Breed1.isin([307,266,265,264]).astype(int)
X["named"] = data.Name.fillna("").str.strip().ne("").astype(int)
X["characters"] = data.Description.fillna("").str.len()
for state in [41326,41401,41327,41336]:
    X[str(state)] = (data.State == state).astype(int)
# Character patterns only. Leave out status words that may reflect later edits.
desc = data.Description.fillna("")
X["words"] = desc.str.split().str.len()
X["digits"] = desc.str.count("[0-9]")
X["capitals"] = desc.str.count("[A-Z]")
X["punctuation"] = desc.str.count(r"[!?.]")
X["han"] = desc.str.count(r"[\u4e00-\u9fff]")
X["links"] = desc.str.contains("http",case=False).astype(int)
X["named_chars"] = data.Name.fillna("").str.strip().str.len()
X["second_breed"] = (data.Breed2 > 0).astype(int)
X["black"] = (data.Color1 == 1).astype(int)
X["coat_colors"] = 1+(data.Color2>0).astype(int)+(data.Color3>0).astype(int)
assert not X.isna().any().any()
cols = list(X)
X = X.to_numpy(dtype=float)
truth = y[test]

# %% Training
def boost():
    return HistGradientBoostingClassifier(max_iter=115, max_leaf_nodes=13,
        min_samples_leaf=42, learning_rate=.065, l2_regularization=3.,
        early_stopping=False, random_state=SEED)

with threadpool_limits(limits=1):
    t0 = time.perf_counter()
    forest = boost().fit(X[train], y[train])
    platt = LogisticRegression(C=10).fit(forest.decision_function(X[cal])[:,None],y[cal])
    pilot_time = time.perf_counter()-t0
    raw = forest.decision_function(X[test])
    t0 = time.perf_counter()
    revised = boost().fit(X[dev], y[dev])
    fit_time = time.perf_counter()-t0
    prob = revised.predict_proba(X[test])[:,1]
    linear = make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
    linear.fit(X[dev],y[dev])
    core = boost().fit(X[dev,:10],y[dev])
    preds = {"Training rate":np.full(len(test), y[dev].mean()),
             "Logistic":linear.predict_proba(X[test])[:,1],
             "Ten fields":core.predict_proba(X[test,:10])[:,1],
             "Pilot Platt":platt.predict_proba(raw[:,None])[:,1],
             "Pilot raw":forest.predict_proba(X[test])[:,1],
             "Care Relay":prob}
print("Single thread final fit (seconds)",round(fit_time,4))

# %% Metrics
def reliability(t,p):
    frame = pd.DataFrame(dict(label=t,score=p,bin=np.minimum(9,(p*10).astype(int))))
    return frame.groupby("bin").agg(mean_score=("score","mean"),observed=("label","mean"),n=("label","size"))

def metrics(t,p):
    vote = p >= .5
    bins = reliability(t,p)
    conf = np.maximum(p,1-p)
    half = np.argsort(-conf,kind="stable")[:len(t)//2]
    top = np.argsort(-p,kind="stable")[:len(t)//5]
    return dict(auc=roc_auc_score(t,p),ap=average_precision_score(t,p),
                accuracy=accuracy_score(t,vote),balanced=balanced_accuracy_score(t,vote),
                precision=precision_score(t,vote,zero_division=0),recall=recall_score(t,vote),
                f1=f1_score(t,vote),brier=brier_score_loss(t,p),loss=log_loss(t,p),
                ece=np.average(abs(bins.mean_score-bins.observed),weights=bins.n),
                confidence=conf.mean(),selective=accuracy_score(t[half],vote[half]),
                top20=t[top].mean())

scores = pd.DataFrame({k:metrics(truth,v) for k,v in preds.items()}).T
display(scores.round(4))
matrix = confusion_matrix(truth,prob>=.5)
print("Rows = actual 0,1. Columns = predicted 0,1",matrix,sep="\n")
bins = reliability(truth,prob)
display(bins.round(3))

# %% Validation
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
# Refit on four folds. No recalibration for this separate training comparison.
def cross_validate(splitter, rows, fields):
    results=[]
    with threadpool_limits(limits=1):
        for a,b in splitter.split(X[rows],y[rows],groups[rows]):
            tr,va=rows[a],rows[b]
            assert set(groups[tr]).isdisjoint(groups[va])
            model=boost().fit(X[tr,:fields],y[tr])
            p=model.predict_proba(X[va,:fields])[:,1]
            results.append(metrics(y[va],p))
    return pd.DataFrame(results)[["auc","ap","accuracy","brier","ece"]]
audit={}
for name,splitter in [("StratifiedGroupKFold",StratifiedGroupKFold(5)),("GroupKFold",GroupKFold(5))]:
    table=cross_validate(splitter,np.arange(len(data)),X.shape[1])
    audit[name]=table.to_dict("records")
    print(name)
    display(table.round(4))
    print("Means",table.mean().round(5).to_dict())
# Independent implementation of the two PawFund recipes using the same test rows.
paw = data[cols[:12]].copy()
paw["length"] = data.Description.fillna("").str.split().str.len()
paw["name"] = data.Name.fillna("").ne("").astype(int)
with threadpool_limits(limits=1):
    for name,base in [("PawFund LR",make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),
                      ("PawFund GBM",HistGradientBoostingClassifier(random_state=7))]:
        preds[name]=base.fit(paw.iloc[dev],y[dev]).predict_proba(paw.iloc[test])[:,1]
        scores.loc[name]=metrics(truth,preds[name])
display(scores[["auc","ap","accuracy","brier","ece","top20"]].round(4))

# %% Uncertainty
def paired_auc(t, p, ref, group, repeats=500):
    # Cluster weights avoid treating profiles from one rescuer as independent.
    rng = np.random.default_rng(SEED)
    keys, index = np.unique(group,return_inverse=True)
    draws = []
    for _ in range(repeats):
        w = np.bincount(rng.integers(len(keys),size=len(keys)),minlength=len(keys))[index]
        if len(np.unique(t[w>0])) < 2:
            continue
        a = roc_auc_score(t,p,sample_weight=w)
        draws.append([a,a-roc_auc_score(t,ref,sample_weight=w)])
    return np.quantile(draws,[.025,.975],axis=0).T.tolist()

ci, delta = paired_auc(truth,prob,preds["Logistic"],groups[test])
print("95% cluster intervals for ROC AUC and difference vs logistic",ci,delta)
slices = {}
for label, condition in {"Cats":data.Type==2,"Dogs":data.Type==1,
        "Age ≥ 12 mo":data.Age>=12,"Age < 12 mo":data.Age<12,
        "No photos":data.PhotoAmt==0,"With photos":data.PhotoAmt>0}.items():
    m = condition.to_numpy()[test]
    slices[label] = dict(n=int(m.sum()),rate=truth[m].mean(),**metrics(truth[m],prob[m]))
display(pd.DataFrame(slices).T[["n","rate","auc","accuracy","recall","brier","ece"]].round(3))

# %% Diagnostics
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
fig,axs=plt.subplots(1,3,figsize=(14,3.6),layout="constrained")
ax=axs[0]
ax.plot([0,1],[0,1],"--",color="#9696ac")
ax.scatter(bins.mean_score,bins.observed,s=12+bins.n/3,color="#5641cc")
ax.set(xlabel="Mean predicted probability",ylabel="Observed share",title="Reliability by score bin",xlim=(0,1),ylim=(0,1))
ax=axs[1]
for i,c in enumerate(["#04a786","#643be4"]):
    ax.hist(prob[truth==i],bins=np.linspace(0,1,21),alpha=.65,label=["Short","Long"][i],color=c)
ax.legend()
ax.set(title="Overlapping outcomes",xlabel="Long stay probability",ylabel="Profiles")
ax=axs[2]
order=np.argsort(-np.maximum(prob,1-prob))
coverage=np.arange(1,11)/10
curve=[((prob>=.5)==truth)[order[:int(len(test)*q)]].mean() for q in coverage]
ax.plot(coverage,curve,"o-",color="#5641cc")
ax.set(title="Selective accuracy",xlabel="Fraction retained by confidence",ylabel="Accuracy",ylim=(.45,1))
plt.savefig(OUT/"diagnostics.png",dpi=150)
plt.show()

# %% Allocation
def grants(frame, budget=2000, unit=20, cap=2, rank="score"):
    """Fund one unit per listing, at most cap per rescuer. Never overspend."""
    if not all(isinstance(x,int) for x in (budget,unit,cap)) or budget<0 or min(unit,cap)<1:
        raise ValueError("Use whole ringgit, positive unit and cap")
    if not frame.PetID.is_unique or frame[["RescuerID",rank,"PetID"]].isna().any().any():
        raise ValueError("Missing values or duplicate listing")
    ranked=frame.sort_values([rank,"PetID"],ascending=[False,True])
    chosen=ranked[ranked.groupby("RescuerID").cumcount()<cap].head(budget//unit).copy()
    chosen["RM"]=unit
    return chosen

def slate(rows):
    # No labels enter the optimizer.
    return pd.DataFrame(dict(PetID=data.PetID.iloc[rows],RescuerID=groups[rows],
        score=prob,age=data.Age.iloc[rows],linear=preds["Logistic"]))

pool=slate(test)

def compare_grants(pool):
    rng=np.random.default_rng(SEED)
    trials=[]
    for key in ["score","age","linear"]+["lottery"]*100:
        if key=="lottery":
            pool=pool.assign(lottery=rng.random(len(pool)))
        chosen=grants(pool,rank=key)
        trials.append(dict(policy=key,RM=chosen.RM.sum(),long_stays=y[chosen.index].sum(),
            recipients=len(chosen),rescuers=chosen.RescuerID.nunique()))
    return pd.DataFrame(trials).groupby("policy").mean()
allocation=compare_grants(pool)
display(allocation)
grant_list=grants(pool)
assert grant_list.RM.sum()<=2000 and grant_list.RescuerID.value_counts().max()<=2
assert grants(pool,19).empty and len(grants(pool,21))==1
grant_list[["PetID","score","RM"]].to_csv(OUT/"grants.csv",index=False)

# %% Export
def flatten(tree):
    # scikit-learn numeric splits only. Verify exported probabilities below.
    nodes=[]
    for n in tree.nodes:
        assert not n["is_categorical"]
        if n["is_leaf"]:
            nodes.append([float(n["value"])])
        else:
            nodes.append([int(n["feature_idx"]),float(n["num_threshold"]),int(n["left"]),int(n["right"])])
    return nodes

bundle={"fields":cols,"trees":[flatten(t[0]) for t in revised._predictors],
        "bias":float(revised._baseline_prediction.ravel()[0]),
        "scale":1.0,"offset":0.0}
def predict(x,model):
    score=model["bias"]
    for tree in model["trees"]:
        node=tree[0]
        while len(node)>1:
            field,threshold,left,right=node
            node=tree[left if x[field]<=threshold else right]
        score+=node[0]
    return 1/(1+np.exp(-(score*model["scale"]+model["offset"])))

payload=json.dumps(bundle,separators=(",",":"),allow_nan=False).encode()
(OUT/"model.json").write_bytes(payload)
loaded=json.loads(payload)
start=time.perf_counter()
check=np.array([predict(row,loaded) for row in X[test]])
elapsed=time.perf_counter()-start
assert np.allclose(prob,check,rtol=0,atol=1e-12)
print("JSON bytes / gzip bytes",len(payload),len(gzip.compress(payload)))
print("Export parity • max error",abs(prob-check).max(),"• Python profiles/sec",round(len(test)/elapsed))
report=dict(audit=audit,rows=len(data),rescuers=len(set(groups)),n=len(test),test_groups=len(set(groups[test])),
    splits={k:len(v) for k,v in splits.items()},scores=scores.to_dict("index"),slices=slices,
    matrix=matrix.tolist(),ci=ci,delta=delta,bins=bins.to_dict("records"),fit_s=fit_time,
    python_per_s=len(test)/elapsed,bytes=len(payload),gzip=len(gzip.compress(payload)),
    sha256=hashlib.sha256(payload).hexdigest(),grants=allocation.to_dict("index"))
(OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
# Supply a validated, encoded intake table with the exported fields for a new round.
def new_round(batch,budget=2000):
    values=batch[cols].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Incomplete batch")
    return grants(batch.assign(score=[predict(row,loaded) for row in values]),budget=budget)
example=data.iloc[test][["PetID","RescuerID"]].copy()
example[cols]=X[test]
assert list(new_round(example).PetID)==list(grant_list.PetID)
if os.getenv("RELAY_BATCH"):
    new_round(pd.read_csv(os.environ["RELAY_BATCH"]))[["PetID","RM","score"]].to_csv(OUT/"fresh.csv",index=False)

# %% Scenario
rows=[]
for cap in [1,2,5]:
    for budget in [500,1000,2000,5000]:
        selected=grants(pool,budget=budget,cap=cap)
        rows.append(dict(cap=cap,budget=budget,listings=len(selected),rescues=selected.RescuerID.nunique(),
                         extended=int(y[selected.index].sum()),unallocated=budget-selected.RM.sum()))
display(pd.DataFrame(rows))
for conversion in [0,.01,.03,.05]:
    gross=1000*conversion*50
    print(f"{conversion:.0%} conversion × 1,000 users × RM 50 = RM {gross:.2f} gross, RM {gross*.97-20:.2f} after 3% processing and RM 20 hosting, RM 0 inference fees")

# %% Challenger
# A second scoring route for shelters with richer records. Never serialize text or vocabulary.
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
safe_text=(desc.str.lower()
    .str.replace(r"https?\S+|\S+@\S+|\d+", " ", regex=True)
    .str.replace(r"\b(adopted|adoption|adopting|adopt|rehomed|reserved|booked|sold|passed|died|updated?|closed|taken|gone|found)\b"," ",regex=True))
cats=data[["Breed1","Breed2","State","Type","Gender","MaturitySize","FurLength","Color1",
           "Health","Sterilized","Dewormed","Vaccinated"]].copy()
cats["age_bucket"]=np.digitize(data.Age,[1,2,3,4,6,8,12,18,24,36,60])
cats["photos"]=np.digitize(data.PhotoAmt,[1,2,4,8,12])
cats["cost"]=np.digitize(data.Fee,[1,50,100,250])
def sponsor_fit(tr,va):
    # Fit vocabularies and encoders strictly within each outer training partition.
    enc=OneHotEncoder(handle_unknown="ignore",min_frequency=6)
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=8,max_features=12000,sublinear_tf=True)
    with threadpool_limits(limits=1):
        train_sparse=hstack([enc.fit_transform(cats.iloc[tr]),2*vec.fit_transform(safe_text.iloc[tr])])
        val_sparse=hstack([enc.transform(cats.iloc[va]),2*vec.transform(safe_text.iloc[va])])
        lr=LogisticRegression(C=.3,max_iter=400).fit(train_sparse,y[tr])
        linear_p=lr.predict_proba(val_sparse)[:,1]
        tree_p=boost().fit(X[tr],y[tr]).predict_proba(X[va])[:,1]
    return .6*tree_p+.4*linear_p,tree_p

t0=time.perf_counter()
sponsor_p,replica=sponsor_fit(dev,test)
assert np.allclose(replica,prob)
print("Batch fit and prediction seconds",round(time.perf_counter()-t0,3))
extended=grants(pool.assign(score=sponsor_p))
print("Extended stays selected in the batch alternative",int(y[extended.index].sum()))
extended[["PetID","score","RM"]].to_csv(OUT/"sponsor-alternative.csv",index=False)
sponsor_metrics=metrics(truth,sponsor_p)
display(pd.DataFrame({"Browser":metrics(truth,prob),"Sponsor batch":sponsor_metrics}).T.round(4))
print("Paired cluster interval vs browser",paired_auc(truth,sponsor_p,prob,groups[test])[1])
# Repeat the published FurGood Micro-Sponsor split with our own estimators.
perm=np.random.default_rng(42).permutation(np.unique(groups))
other=np.isin(groups,perm[:len(perm)//5])
assert other.sum()==2848
alt,basic=sponsor_fit(np.flatnonzero(~other),np.flatnonzero(other))
shared=pd.DataFrame({"Browser":metrics(y[other],basic),"Sponsor batch":metrics(y[other],alt)}).T
display(shared[["auc","ap","accuracy","brier","loss","ece"]].round(4))
comparisons=[]
for splitter in [StratifiedGroupKFold(5),GroupKFold(5)]:
    for i,(tr,va) in enumerate(splitter.split(X,y,groups)):
        p,_=sponsor_fit(tr,va)
        comparisons.append(dict(split=type(splitter).__name__,fold=i+1,**metrics(y[va],p)))
batch_cv=pd.DataFrame(comparisons)
display(batch_cv.groupby("split")[["auc","ap","accuracy","brier","loss","ece"]].mean().round(5))
_ = (OUT/"sponsor.json").write_text(json.dumps(dict(primary=sponsor_metrics,
    selected=int(y[extended.index].sum()),shared=shared.to_dict("index"),
    folds=comparisons),indent=2))
