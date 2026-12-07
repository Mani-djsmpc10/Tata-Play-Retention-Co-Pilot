"""Customer segmentation, next-cycle spend modelling and revenue-at-risk ranking."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from joblib import dump
ROOT=Path(__file__).resolve().parents[1]
CLUSTER=['tenure_months','hours_watched_per_week','monthly_recharge_inr']
SPEND=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']

def run():
    """Fit K-means and spend regressors, then produce segments and priority outputs."""
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); test=pd.read_csv(ROOT/'outputs/test_scores.csv')
    scaler=StandardScaler(); z=scaler.fit_transform(s[CLUSTER]); km_rows=[]; models={}
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); sil=silhouette_score(z,km.labels_)
        km_rows.append({'k':k,'inertia':km.inertia_,'silhouette':sil}); models[k]=km
    k=4; km=models[k]; s['segment_id']=km.labels_
    prof=s.groupby('segment_id').agg(size=('subscriber_id','size'),mean_tenure=('tenure_months','mean'),mean_hours=('hours_watched_per_week','mean'),mean_monthly_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
    premium=int(prof.loc[prof.mean_monthly_recharge.idxmax(),'segment_id']); risk=int(prof.loc[prof.churn_rate.idxmax(),'segment_id'])
    names={}
    for _,row in prof.iterrows():
        sid=int(row.segment_id)
        names[sid]='Premium Loyalists' if sid==premium else ('At-Risk Subscribers' if sid==risk else (['Value Viewers','Engaged Families','Growing Subscribers'][sid%3]))
    s['segment_name']=s.segment_id.map(names)
    s[['subscriber_id','segment_id','segment_name']].to_csv(ROOT/'outputs/segments.csv',index=False)
    # new subscriber hand-assignment to nearest centroid
    new={'tenure_months':4,'hours_watched_per_week':15,'monthly_recharge_inr':520}
    zn=scaler.transform(pd.DataFrame([new])[CLUSTER])[0]; dist=np.linalg.norm(km.cluster_centers_-zn,axis=1); manual=int(np.argmin(dist)); assert manual==int(km.predict([zn])[0])
    # correlation
    corr=s[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr()
    pairs=[{'feature_1':a,'feature_2':b,'correlation':float(corr.loc[a,b])} for i,a in enumerate(corr.columns) for b in corr.columns[i+1:] if abs(corr.loc[a,b])>.9]
    # spend regression on non-churners with observed next cycle spend
    d=s[s.churned==0].dropna(subset=['next_cycle_recharge_inr']).copy(); X=d[SPEND]; y=d.next_cycle_recharge_inr
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    results={}; fitted={}
    for name,est in [('linear',LinearRegression()),('ridge',Ridge()),('lasso',Lasso(max_iter=10000))]:
        pipe=Pipeline([('scale',StandardScaler()),('model',est)])
        if name=='linear': pipe.fit(Xtr,ytr); best_alpha=None; cvscore=float(np.mean(cross_val_score(pipe,Xtr,ytr,cv=5,scoring='r2')))
        else:
            grid=GridSearchCV(pipe,{'model__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]},cv=5,scoring='r2',n_jobs=1).fit(Xtr,ytr)
            pipe=grid.best_estimator_; best_alpha=grid.best_params_['model__alpha']; cvscore=grid.best_score_
        pr=pipe.predict(Xte); results[name]={'alpha':best_alpha,'cv_r2':cvscore,'test_r2':r2_score(yte,pr),'mae':mean_absolute_error(yte,pr),'rmse':float(np.sqrt(mean_squared_error(yte,pr)))}; fitted[name]=pipe
    # Lasso zero coefficients
    lcoef=fitted['lasso'].named_steps['model'].coef_; zeros=[f for f,c in zip(SPEND,lcoef) if abs(c)<1e-10]
    # stability of standardised hours coefficient
    st={}
    for nm,est in [('linear',LinearRegression()),('ridge30',Ridge(alpha=30))]:
        vals=[]
        for seed in range(5):
            xx=Xtr.sample(frac=.8,random_state=seed); yy=ytr.loc[xx.index]
            pp=Pipeline([('scale',StandardScaler()),('model',est)]).fit(xx,yy); vals.append(float(pp.named_steps['model'].coef_[SPEND.index('hours_watched_per_week')]))
        st[nm]={'coefficients':vals,'population_std':float(np.std(vals,ddof=0))}
    # choose ridge pipeline (grid selected) and predict all test subscribers, including churners
    ridge=fitted['ridge']; dump(ridge,ROOT/'outputs/spend_ridge.joblib')
    joined=test.merge(s[['subscriber_id','segment_name']],on='subscriber_id',how='left')
    test_features=s.set_index('subscriber_id').loc[joined.subscriber_id,SPEND]
    spend_pred=ridge.predict(test_features)
    joined['predicted_next_recharge_inr']=spend_pred; joined['revenue_at_risk_inr']=joined.churn_probability*joined.predicted_next_recharge_inr
    priority=joined.sort_values('revenue_at_risk_inr',ascending=False).head(15).copy()
    priority.rename(columns={'predicted_next_recharge_inr':'predicted_next_recharge_inr'},inplace=True)
    priority[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']].to_csv(ROOT/'outputs/retention_priority.csv',index=False)
    # segment profile outputs
    prof['segment_name']=prof.segment_id.map(names); prof.to_csv(ROOT/'outputs/segment_profile.csv',index=False)
    report={'kmeans':km_rows,'chosen_k':k,'segment_profile':prof.to_dict('records'),'premium_segment':names[premium],'at_risk_segment':names[risk],'new_subscriber_example':{'features':new,'segment_id':manual,'segment_name':names[manual],'centroid_distances':dist.tolist()},'correlations':corr.to_dict(),'high_correlations':pairs,'spend_split':{'train':len(Xtr),'test':len(Xte)},'spend_models':results,'lasso_zero_coefficients':zeros,'stability':st,'priority_sum_revenue_at_risk':float(priority.revenue_at_risk_inr.sum()),'priority_churners':int(priority.churned.sum()),'priority_rows':len(priority)}
    (ROOT/'outputs/part_c_report.json').write_text(json.dumps(report,indent=2,default=float)); return report
if __name__=='__main__': print(json.dumps(run(),indent=2,default=float))
