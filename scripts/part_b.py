"""Train leakage-safe churn models, tune thresholds by business cost, and persist test scores."""
from pathlib import Path
import sys,json, warnings
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from joblib import dump,load
from features import build_features,NUMERIC,CATEGORICAL,FEATURES
ROOT=Path(__file__).resolve().parents[1]

def make_preprocessor():
    """Create numeric and categorical preprocessing fitted only on training data."""
    return ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),NUMERIC),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),CATEGORICAL)])

def metrics(y,pred):
    """Calculate classification metrics for the churn class."""
    return {'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0)}

def run():
    """Execute split, leakage experiment, CV tuning, threshold selection and test evaluation."""
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv')
    d=build_features(s,r); y=d.churned.astype(int); X=d[FEATURES]
    X_trainval,X_test,y_trainval,y_test,idx_tv,idx_test=train_test_split(X,y,d.index,test_size=.2,stratify=y,random_state=42)
    X_train,X_val,y_train,y_val,idx_train,idx_val=train_test_split(X_trainval,y_trainval,idx_tv,test_size=.25,stratify=y_trainval,random_state=42)
    prep=make_preprocessor(); baseline={'accuracy':accuracy_score(y_val,np.zeros(len(y_val),dtype=int)),'f1':0.0}
    # leakage demonstration
    leakcols=FEATURES+['closure_request_logged','next_cycle_recharge_inr']
    leak_num=NUMERIC+['next_cycle_recharge_inr']; leak_cat=CATEGORICAL+['closure_request_logged']
    leakprep=ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),leak_num),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),leak_cat)])
    leakpipe=Pipeline([('prep',leakprep),('model',RandomForestClassifier(n_estimators=100,random_state=42))])
    leakpipe.fit(d.loc[idx_train,leakcols],y_train); leakpred=leakpipe.predict(d.loc[idx_val,leakcols])
    safe_rf=Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(n_estimators=100,random_state=42))]); safe_rf.fit(X_train,y_train); safe_pred=safe_rf.predict(X_val)
    leak={'with_leakage':metrics(y_val,leakpred),'without_leakage':metrics(y_val,safe_pred)}
    # simple validation models and tree depth sweep
    log=Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=1000))]); log.fit(X_train,y_train)
    tree=Pipeline([('prep',make_preprocessor()),('model',DecisionTreeClassifier(random_state=42))]); tree.fit(X_train,y_train)
    rf=Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(n_estimators=100,random_state=42))]); rf.fit(X_train,y_train)
    simple={'logistic_validation':metrics(y_val,log.predict(X_val)),'tree_train_accuracy':accuracy_score(y_train,tree.predict(X_train)),'tree_validation_f1':f1_score(y_val,tree.predict(X_val)),'rf_train_accuracy':accuracy_score(y_train,rf.predict(X_train)),'rf_validation_f1':f1_score(y_val,rf.predict(X_val))}
    depths=[]
    for depth in range(1,11):
        m=Pipeline([('prep',make_preprocessor()),('model',DecisionTreeClassifier(max_depth=depth,random_state=42))]); m.fit(X_train,y_train)
        depths.append({'max_depth':depth,'train_accuracy':accuracy_score(y_train,m.predict(X_train)),'validation_f1':f1_score(y_val,m.predict(X_val))})
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    loggrid=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=1000))]),{'model__C':[.01,.1,1,10,100]},cv=cv,scoring='f1',n_jobs=1).fit(X_train,y_train)
    rfgrid=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(random_state=42))]),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]},cv=cv,scoring='f1',n_jobs=1).fit(X_train,y_train)
    tuned={'logistic':loggrid.best_estimator_,'random_forest':rfgrid.best_estimator_}
    thresholds=np.round(np.arange(.10,.901,.05),2); cost_curves={}; chosen={}
    for name,model in tuned.items():
        prob=model.predict_proba(X_val)[:,1]; rows=[]
        for t in thresholds:
            pred=prob>=t; fn=int(((y_val==1)&(~pred)).sum()); fp=int(((y_val==0)&pred).sum()); cost=1200*fn+300*fp
            rows.append({'threshold':float(t),'missed_churners':fn,'needless_offers':fp,'cost_inr':int(cost)})
        best=min(rows,key=lambda x:(x['cost_inr'],x['threshold'])); chosen[name]=best; cost_curves[name]=rows
    # Select based only on validation cost; tie-break toward logistic interpretability
    selected_name=min(chosen,key=lambda n:(chosen[n]['cost_inr'],0 if n=='logistic' else 1)); selected=tuned[selected_name]; threshold=chosen[selected_name]['threshold']
    prob=selected.predict_proba(X_test)[:,1]; pred=prob>=threshold
    tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel(); test_metrics=metrics(y_test,pred); test_cost=int(1200*fn+300*fp)
    # persist and verify exact predictions
    ROOT.joinpath('outputs').mkdir(exist_ok=True); dump(selected,ROOT/'outputs/churn_model.joblib'); reloaded=load(ROOT/'outputs/churn_model.joblib')
    assert np.array_equal(selected.predict(X_test),reloaded.predict(X_test))
    pd.DataFrame({'subscriber_id':d.loc[idx_test,'subscriber_id'].values,'churn_probability':prob,'churned':y_test.values}).to_csv(ROOT/'outputs/test_scores.csv',index=False)
    # explainability from RF and logistic coefficients
    rfbest=rfgrid.best_estimator_; names=rfbest.named_steps['prep'].get_feature_names_out(); imp=rfbest.named_steps['model'].feature_importances_
    top=[{'feature':str(names[i]),'importance':float(imp[i])} for i in np.argsort(imp)[::-1][:5]]
    lr=loggrid.best_estimator_; lnames=lr.named_steps['prep'].get_feature_names_out(); coef=lr.named_steps['model'].coef_[0]
    wanted={f:float(coef[list(lnames).index('num__'+f)]) for f in ['support_calls_90d','tenure_months','n_failed_6m']}
    pre=make_preprocessor().fit(X_train); transformed=pre.transform(X_train); assert not np.isnan(transformed.toarray() if hasattr(transformed,'toarray') else transformed).any()
    learned={'output_columns':len(pre.get_feature_names_out()),'median_age':float(pre.named_transformers_['num'].named_steps['imputer'].statistics_[NUMERIC.index('age')]),'scaler_mean_tenure':float(pre.named_transformers_['num'].named_steps['scaler'].mean_[NUMERIC.index('tenure_months')]),'full_data_mean_tenure':float(X.tenure_months.mean())}
    out={'class_balance':{'churners':int(y.sum()),'total':len(y),'pct':float(y.mean()*100)},'split':{'train':len(X_train),'validation':len(X_val),'test':len(X_test),'train_churners':int(y_train.sum()),'validation_churners':int(y_val.sum()),'test_churners':int(y_test.sum())},'leakage':leak,'preprocessing':learned,'baseline':baseline,'simple_models':simple,'tree_depth_sweep':depths,'grid_search':{'combinations':45,'fits':225,'logistic':{'params':loggrid.best_params_,'mean_f1':loggrid.best_score_,'std_f1':float(loggrid.cv_results_['std_test_score'][loggrid.best_index_])},'random_forest':{'params':rfgrid.best_params_,'mean_f1':rfgrid.best_score_,'std_f1':float(rfgrid.cv_results_['std_test_score'][rfgrid.best_index_])}},'thresholds':chosen,'selected_model':selected_name,'test':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),**test_metrics,'cost_inr':test_cost,'no_action_cost_inr':int(1200*y_test.sum()),'all_offer_cost_inr':int(300*(y_test==0).sum())},'random_forest_top_features':top,'logistic_coefficients':wanted}
    (ROOT/'outputs/part_b_report.json').write_text(json.dumps(out,indent=2,default=float)); return out
if __name__=='__main__': print(json.dumps(run(),indent=2,default=float))
