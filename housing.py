"""Reproducible educational housing regression workflow."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC=['bedrooms','bathrooms','sqft_living','sqft_lot','floors','waterfront','view','condition','sqft_above','sqft_basement','yr_built','yr_renovated']
CATEGORICAL=['city','statezip']

def prepare(frame):
    if 'price' not in frame: raise ValueError('Le CSV doit contenir la colonne price.')
    raw_count=len(frame)
    frame=frame.drop_duplicates().copy()
    frame['price']=pd.to_numeric(frame['price'],errors='coerce')
    frame=frame.loc[np.isfinite(frame['price']) & (frame['price']>0)].copy()
    numeric=[c for c in NUMERIC if c in frame]
    for col in numeric: frame[col]=pd.to_numeric(frame[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
    numeric=[c for c in numeric if frame[c].notna().any()]
    categorical=[c for c in CATEGORICAL if c in frame and frame[c].notna().any()]
    for col in categorical: frame[col]=frame[col].map(lambda v:str(v) if pd.notna(v) else np.nan)
    features=numeric+categorical
    if not features: raise ValueError('Aucune variable reconnue : fournir notamment sqft_living, bedrooms ou bathrooms.')
    if len(frame)<50: raise ValueError('Au moins 50 lignes valides sont nécessaires pour cette comparaison pédagogique.')
    info={'rows_received':raw_count,'rows_used':len(frame),'rows_removed':raw_count-len(frame),'features':features,'numeric':numeric,'categorical':categorical}
    return frame.reset_index(drop=True),info

def train(frame):
    frame,info=prepare(frame)
    X=frame[info['features']];y=frame['price']
    groups=None
    if 'street' in frame and frame['street'].notna().all():
        groups=frame['street'].astype(str).str.strip().str.lower()
        for col in ['city','statezip']:
            if col in frame:groups=groups+'|'+frame[col].fillna('').astype(str).str.lower()
        if groups.nunique()<10: raise ValueError('Trop peu de biens distincts pour séparer les données de façon fiable.')
        train_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
        cv=GroupKFold(n_splits=3);fit_groups=groups.iloc[train_idx]
        info['split']='Grouped by property address; addresses excluded from model features'
    else:
        train_idx,test_idx=train_test_split(np.arange(len(frame)),test_size=.2,random_state=42)
        cv=KFold(n_splits=3,shuffle=True,random_state=42);fit_groups=None
        info['split']='Random 80/20; property duplication cannot be ruled out without complete street identifiers'
    X_train=X.iloc[train_idx];X_test=X.iloc[test_idx];y_train=y.iloc[train_idx];y_test=y.iloc[test_idx]
    parts=[]
    if info['numeric']:parts.append(('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),info['numeric']))
    if info['categorical']:parts.append(('location',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),info['categorical']))
    candidates={'Linear regression':LinearRegression(),'Ridge':Ridge(alpha=10,solver='lsqr'),'Random forest':RandomForestRegressor(n_estimators=100,min_samples_leaf=3,random_state=42,n_jobs=1)}
    comparison=[];models={}
    for name,estimator in candidates.items():
        pipe=Pipeline([('prepare',ColumnTransformer(parts)),('model',estimator)])
        scores=-cross_val_score(pipe,X_train,y_train,cv=cv,groups=fit_groups,scoring='neg_mean_absolute_error',n_jobs=1)
        comparison.append({'model':name,'cv_mae':float(scores.mean()),'cv_mae_std':float(scores.std())});models[name]=pipe
    winner=min(comparison,key=lambda row:row['cv_mae'])['model']
    model=models[winner].fit(X_train,y_train)
    predictions=model.predict(X_test)
    baseline=DummyRegressor(strategy='median').fit(np.zeros((len(y_train),1)),y_train).predict(np.zeros((len(y_test),1)))
    def metrics(pred):return {'MAE':float(mean_absolute_error(y_test,pred)),'RMSE':float(np.sqrt(mean_squared_error(y_test,pred))),'R2':float(r2_score(y_test,pred))}
    report={**info,'selected_model':winner,'selection':'Lowest three-fold validation MAE on training data only','train_rows':len(train_idx),'test_rows':len(test_idx),'random_seed':42,'validation':comparison,'test_metrics':metrics(predictions),'baseline_test_metrics':metrics(baseline),'dataset_sha256':hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),'limits':['Historical educational dataset; not a current property valuation.','Price currency and source must be documented by the dataset owner.','No filtering by expensive-house quantiles; positive-price target population only.']}
    diagnostic=pd.DataFrame({'actual':y_test.to_numpy(),'predicted':predictions});diagnostic['residual']=diagnostic['actual']-diagnostic['predicted']
    return model,report,diagnostic,X_train

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--output',default='reports/run');args=parser.parse_args()
    if not Path(args.data).is_file():parser.error('CSV absent. Le fichier original house.csv ne figure pas dans le dépôt ; fournissez votre copie autorisée.')
    model,report,diagnostic,_=train(pd.read_csv(args.data))
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    diagnostic.to_csv(output/'predictions.csv',index=False)
    print(json.dumps({'selected_model':report['selected_model'],'test_metrics':report['test_metrics']},indent=2))
