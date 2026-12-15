# Reproduces every number in medium_silent_ml_bugs.md (scikit-learn 1.10, imbalanced-learn 0.14, category_encoders 2.13). ~30 s on 4 cores.
import numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import TargetEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
R=range(20)
def ms(a): a=np.array(a); return f"{a.mean():.3f} ± {a.std():.3f}"
# 1 feature selection before split, noise
b,g=[],[]
for s in R:
    rng=np.random.default_rng(s); X=rng.normal(size=(200,10000)); y=rng.integers(0,2,200)
    Xk=SelectKBest(f_classif,k=20).fit_transform(X,y); a,c,d,e=train_test_split(Xk,y,random_state=s)
    b.append(LogisticRegression().fit(a,d).score(c,e))
    a,c,d,e=train_test_split(X,y,random_state=s); sk=SelectKBest(f_classif,k=20).fit(a,d)
    g.append(LogisticRegression().fit(sk.transform(a),d).score(sk.transform(c),e))
print("SEL acc noise", ms(b), ms(g))
# 2 SMOTE before split
Xi,yi=make_classification(2000,20,n_informative=4,weights=[0.95],flip_y=0.02,random_state=0)
b,g=[],[]
for s in R:
    Xr,yr=SMOTE(random_state=s).fit_resample(Xi,yi); a,c,d,e=train_test_split(Xr,yr,random_state=s,stratify=yr)
    m=RandomForestClassifier(100,random_state=0,n_jobs=-1).fit(a,d); b.append(roc_auc_score(e,m.predict_proba(c)[:,1]))
    a,c,d,e=train_test_split(Xi,yi,random_state=s,stratify=yi); a2,d2=SMOTE(random_state=s).fit_resample(a,d)
    m=RandomForestClassifier(100,random_state=0,n_jobs=-1).fit(a2,d2); g.append(roc_auc_score(e,m.predict_proba(c)[:,1]))
print("SMOTE auc", ms(b), ms(g))
# 3 target encoding before split, noise
b,g=[],[]
for s in R:
    rng=np.random.default_rng(s); n=2000
    cat=rng.integers(0,500,n).reshape(-1,1); yy=rng.integers(0,2,n)
    Te=TargetEncoder(target_type="binary",random_state=0).fit(cat,yy).transform(cat)
    a,c,d,e=train_test_split(Te,yy,random_state=s)
    b.append(roc_auc_score(e,RandomForestClassifier(50,random_state=0,n_jobs=-1).fit(a,d).predict_proba(c)[:,1]))
    a,c,d,e=train_test_split(cat,yy,random_state=s); te=TargetEncoder(target_type="binary",random_state=0)
    a2=te.fit_transform(a,d); c2=te.transform(c)
    g.append(roc_auc_score(e,RandomForestClassifier(50,random_state=0,n_jobs=-1).fit(a2,d).predict_proba(c2)[:,1]))
print("TE auc noise", ms(b), ms(g))
# 4 tuning on test, noise
b,g=[],[]
for s in R:
    rng=np.random.default_rng(s); X=rng.normal(size=(300,20)); y=rng.integers(0,2,300)
    a,c,d,e=train_test_split(X,y,random_state=s)
    b.append(max(KNeighborsClassifier(n_neighbors=k).fit(a,d).score(c,e) for k in range(1,31)))
    gs=GridSearchCV(KNeighborsClassifier(),{"n_neighbors":list(range(1,31))},cv=5).fit(a,d)
    g.append(gs.score(c,e))
print("TUNE acc noise", ms(b), ms(g))
# 5 seeds
X,y=load_breast_cancer(return_X_y=True); sc=[]
for s in range(30):
    a,c,d,e=train_test_split(X,y,test_size=0.2,random_state=s)
    sc.append(RandomForestClassifier(100,random_state=s,n_jobs=-1).fit(a,d).score(c,e))
sc=np.array(sc); print("SEED", sc.min(), sc.max(), sc.std(), np.median(sc))
# Side check quoted in section 2: StandardScaler before the split, k-NN, breast cancer
from sklearn.preprocessing import StandardScaler
b,g=[],[]
for s in R:
    a,c,d,e=train_test_split(StandardScaler().fit_transform(X),y,random_state=s); b.append(KNeighborsClassifier().fit(a,d).score(c,e))
    a,c,d,e=train_test_split(X,y,random_state=s); st=StandardScaler().fit(a); g.append(KNeighborsClassifier().fit(st.transform(a),d).score(st.transform(c),e))
print("SCALER acc", ms(b), ms(g))
# Side check quoted in section 2: TargetEncoder.fit_transform (cross-fitting) on the full data before the split
b=[]
for s in R:
    rng=np.random.default_rng(s); n=2000
    cat=rng.integers(0,500,n).reshape(-1,1); yy=rng.integers(0,2,n)
    Te=TargetEncoder(target_type="binary",random_state=0).fit_transform(cat,yy)
    a,c,d,e=train_test_split(Te,yy,random_state=s)
    b.append(roc_auc_score(e,RandomForestClassifier(50,random_state=0,n_jobs=-1).fit(a,d).predict_proba(c)[:,1]))
print("TE fit_transform full auc", ms(b))
# Side check quoted in the ml-linter section: category_encoders TargetEncoder.fit_transform on the full data (no cross-fitting)
import pandas as pd
from category_encoders import TargetEncoder as CETargetEncoder
b,g=[],[]
for s in R:
    rng=np.random.default_rng(s); n=2000
    cat=pd.DataFrame({"zip":rng.integers(0,500,n).astype(str)}); yy=pd.Series(rng.integers(0,2,n))
    a,c,d,e=train_test_split(CETargetEncoder().fit_transform(cat,yy),yy,random_state=s)
    b.append(roc_auc_score(e,RandomForestClassifier(50,random_state=0,n_jobs=-1).fit(a,d).predict_proba(c)[:,1]))
    a,c,d,e=train_test_split(cat,yy,random_state=s); t=CETargetEncoder().fit(a,d)
    g.append(roc_auc_score(e,RandomForestClassifier(50,random_state=0,n_jobs=-1).fit(t.transform(a),d).predict_proba(t.transform(c))[:,1]))
print("CE TargetEncoder auc", ms(b), ms(g))
