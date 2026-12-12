"""E008 fixed model families and training-only nested selection.

Importing this module performs no data reads. Optional libraries are isolated.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

import calibration_extension as ce
import forecast_extension as old
import microstructure_data as data
import research as r

SEED = 20261203
LGB = dict(objective='regression',learning_rate=0.05,num_leaves=4,max_depth=2,
           min_data_in_leaf=512,lambda_l2=1000.,max_bin=63,verbosity=-1,
           num_threads=1,deterministic=True,force_col_wise=True,seed=SEED,
           feature_pre_filter=False)
SEARCH = dict(max_depth=[2,3,4],min_data_in_leaf=[512,2048],lambda_l2=[100.,1000.,10000.],
              learning_rate=[.03,.05],num_boost_round=[60,120],extra_trees=[False,True])
MODELS = tuple(f'{f}_{g}' for f in ('R','T') for g in data.feature_groups()) + (
    'R_ALL_D','T_ALL_D','L_H3','L_ALL','L_EXTRA','L_TUNE','C15','C20','C_TUNE','SEQ_RIDGE','CNN_GRU')
CONTROLS=('R_BASE','R_BASE_PERP','T_BASE','T_BASE_PERP')
EXTRA_PAIRS = tuple((f'{f}_{a}',f'{f}_{b}') for f in ('R','T') for a,b in
                   [('Q','WM'),('OS','WM'),('OB','OS'),('ALL_D','ALL')]) + (
    ('R_WM','R_BASE'),('T_WM','T_BASE'),('R_FLOW','R_BASE_PERP'),('T_FLOW','T_BASE_PERP'),
    ('R_PRESS','R_BASE_PERP'),('T_PRESS','T_BASE_PERP'),('R_ALL','R_BASE_PERP'),('T_ALL','T_BASE_PERP'),
    ('L_H3','R_BASE_PERP'),('L_ALL','T_ALL'),('L_EXTRA','L_ALL'),('L_TUNE','L_ALL'),
    ('C15','L_ALL'),('C20','C15'),('C_TUNE','C15'),('SEQ_RIDGE','R_ALL'),('CNN_GRU','SEQ_RIDGE'))


def pairs(horizon):
    incumbent = 'T_spot' if horizon == 5 else 'perp_flow'
    controls=[('R_BASE','spot_pressure'),('R_BASE_PERP','perp_flow'),('T_BASE','T_spot'),('T_BASE_PERP','T_perp')]
    return list(dict.fromkeys([(m,incumbent) for m in MODELS]+list(EXTRA_PAIRS)+controls))


CONFIG = dict(experiment='E008',windows=list(data.WINDOWS),models=list(MODELS),controls=list(CONTROLS),
    pairs={str(h):pairs(h) for h in (5,30)},groups=data.feature_groups(),seed=SEED,
    ridge_penalty=.01,tree=ce.TREE,lgb=LGB,lgb_rounds=60,
    tuning_trials_per_outer_horizon_family=12,search=SEARCH,
    classifier_cost_multipliers=[1.5,2.0],cost_reference_fee_per_leg_bp=10.,
    cost_reference_slippage_per_leg_bp=.5,classifier_min_class_n=10,
    classification_action_probability=.6,sequence_seconds=30,sequence_fields=list(data.SEQUENCE_FIELDS),
    cnn_channels=8,gru_hidden=8,cnn_kernel=3,neural_epochs=8,neural_batch=1024,
    neural_learning_rate=.001,neural_weight_decay=.01,
    clipping_quantiles=[.001,.999],primary_adoption_rmse_percent=.1,
    prior_primary_comparisons=148,new_primary_comparisons=sum(len(pairs(h)) for h in (5,30)),
    prior_adaptive_allocations=1,prior_economic_cells=136,
    inference='EXPLORATORY reuse of development; per-horizon assessment, never holdout selection')


@dataclass
class Clip:
    low: np.ndarray
    high: np.ndarray
    active: np.ndarray

    @classmethod
    def fit(cls,x,unclipped=()):
        x=np.asarray(x,float)
        if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
            raise ValueError('Finite training matrix required')
        active=np.ones(x.shape[1],dtype=bool)
        active[list(unclipped)]=False
        return cls(*np.quantile(x,CONFIG['clipping_quantiles'],axis=0),active)

    def apply(self,x):
        return np.where(self.active,np.clip(x,self.low,self.high),x)


def cost_labels(y,spread,multiplier=1.5):
    """Supplementary midpoint move classes, NOT executable returns."""
    threshold=multiplier*(21.+np.asarray(spread))
    if np.any(threshold<=0) or not np.isfinite(threshold).all():
        raise ValueError('Invalid cost threshold')
    return np.where(y < -threshold,0,np.where(y > threshold,2,1))


def class_scores(labels,probabilities,prior):
    labels=np.asarray(labels,int);p=np.asarray(probabilities,float)
    if p.shape!=(len(labels),3) or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Invalid three-class probabilities')
    predicted=np.argmax(p,axis=1)
    confusion=np.zeros((3,3),dtype=int)
    np.add.at(confusion,(labels,predicted),1)
    detail=[]
    for k in (0,2):
        tp=int(confusion[k,k]);fp=int(confusion[:,k].sum()-tp);fn=int(confusion[k].sum()-tp)
        detail.append(dict(label=k-1,support=int((labels==k).sum()),predicted=int((predicted==k).sum()),
            precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.))
    onehot=np.eye(3)[labels];prior=np.broadcast_to(prior,p.shape)
    return dict(n=len(labels),confusion=confusion.tolist(),classes=detail,
        nonflat_macro_f1=float(np.mean([d['f1'] for d in detail])),
        log_loss=float(-np.log(np.clip(p[np.arange(len(labels)),labels],1e-12,1)).mean()),
        prior_log_loss=float(-np.log(np.clip(prior[np.arange(len(labels)),labels],1e-12,1)).mean()),
        brier=float(np.mean(np.sum((p-onehot)**2,axis=1))),
        prior_brier=float(np.mean(np.sum((prior-onehot)**2,axis=1))),
        high_confidence_n=int((np.maximum(p[:,0],p[:,2])>=.6).sum()))


def fit_lgb(x,y,*,params=None,labels=None,unclipped=()):
    import lightgbm as lgb
    params={**LGB,**(params or {})}
    rounds=params.pop('num_boost_round',60)
    clip=Clip.fit(x,unclipped);values=clip.apply(x)
    meta=dict(params=params,rounds=rounds,clip_low=clip.low.tolist(),clip_high=clip.high.tolist(),clip_active=clip.active.tolist())
    if labels is not None:
        labels=np.asarray(labels,int)
        counts=np.bincount(labels,minlength=3)
        prior=counts/counts.sum()
        means=np.array([y[labels==k].mean() if counts[k] else 0. for k in range(3)])
        meta.update(class_counts=counts.tolist(),class_prior=prior.tolist(),class_mean_bp=means.tolist(),
                    sufficient_training_support=bool(np.all(counts>=10)))
        if not meta['sufficient_training_support']:
            return (None,clip,means,prior),meta
        params.update(objective='multiclass',num_class=3)
        target=labels
    else:
        target=y;means=prior=None
    fitted=lgb.train(params,lgb.Dataset(values,label=target),num_boost_round=rounds)
    return (fitted,clip,means,prior),meta


def predict_lgb(model,x):
    fitted,clip,means,prior=model
    if fitted is None:
        probability=np.broadcast_to(prior,(len(x),3)).copy()
        return probability@means,probability
    pred=fitted.predict(clip.apply(x),num_threads=1)
    return (pred,None) if means is None else (pred@means,pred)


def tune_lgb(x,y,times,study_start,outer_start,spread,classification=False,unclipped=()):
    """Twelve trials, two purged chronological INNER folds per outer fit.

    Never receives outer validation features/labels. Every inner clip/bin fit is
    independent; outer-training preprocessing cannot leak into inner validation.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if np.any(times+30*r.SECOND>=outer_start):
        raise PermissionError('Nested search received outer labels')
    windows=ce.inner_windows(study_start,outer_start)
    splits=[]
    for start,end in windows:
        train=times+30*r.SECOND<start
        valid=(times>=start)&(times+30*r.SECOND<end)
        if min(train.sum(),valid.sum())<100:
            raise ValueError('Insufficient fixed inner chronology')
        splits.append((train,valid))
    def objective(trial):
        params={k:trial.suggest_categorical(k,v) for k,v in SEARCH.items()}
        params['num_leaves']=2**params['max_depth']
        scores=[];support=[]
        for train,valid in splits:
            labels=cost_labels(y[train],spread[train]) if classification else None
            fitted,meta=fit_lgb(x[train],y[train],params=params,labels=labels,unclipped=unclipped)
            pred,prob=predict_lgb(fitted,x[valid])
            if classification:
                score=class_scores(cost_labels(y[valid],spread[valid]),prob,np.array(meta['class_prior']))['nonflat_macro_f1']
                support.append(meta['sufficient_training_support'])
                scores.append(-score)
            else:
                scores.append(float(np.mean((y[valid]-pred)**2)/max(np.mean(y[valid]**2),1e-12)))
        trial.set_user_attr('inner_scores',scores)
        trial.set_user_attr('classification_support',support)
        return float(np.mean(scores))
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=SEED,n_startup_trials=6))
    study.optimize(objective,n_trials=12,n_jobs=1)
    params=study.best_params.copy();params['num_leaves']=2**params['max_depth']
    record=dict(best_trial=study.best_trial.number,best_params=params,
        objective='negative_nonflat_macro_F1' if classification else 'relative_MSE',
        inner_windows=windows,trials=[dict(number=t.number,params=t.params,value=t.value,details=t.user_attrs) for t in study.trials])
    return params,record


def sequence_matrix(table,indices):
    values=np.column_stack([table[f].to_numpy() for f in data.SEQUENCE_FIELDS]).astype('float32')
    indices=np.asarray(indices,int)
    if len(indices) and indices.min()<29:
        raise ValueError('Sequence history not available')
    result=values[indices[:,None]-np.arange(29,-1,-1)[None,:]]
    if not np.isfinite(result).all():
        raise ValueError('Sequence crosses a gap')
    return result


def fit_sequence(x,y,neural=False):
    """Fixed L1-sequence adaptation; does not pretend to have depth matrices."""
    mean=x.mean(axis=(0,1),dtype=np.float64)
    scale=x.std(axis=(0,1),dtype=np.float64);scale=np.where(scale>1e-12,scale,1.)
    values=np.clip((x-mean)/scale,-20,20).astype('float32')
    meta=dict(mean=mean.tolist(),scale=scale.tolist(),neural=neural)
    if not neural:
        from sklearn.linear_model import Ridge
        model=Ridge(alpha=.01*len(y),solver='lsqr',tol=1e-6,max_iter=1000).fit(values.reshape(len(x),-1),y)
        meta.update(alpha=.01*len(y),iterations=model.n_iter_.tolist())
        return (model,mean,scale,0.,1.),meta
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv=nn.Conv1d(x.shape[2],8,3)
            self.gru=nn.GRU(8,8,batch_first=True)
            self.head=nn.Linear(8,1)
            nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        def forward(self,z):
            z=torch.relu(self.conv(z.transpose(1,2))).transpose(1,2)
            _,hidden=self.gru(z)
            return self.head(hidden[-1]).squeeze(-1)
    model=Network()
    ymean=float(y.mean());yscale=max(float(y.std()),1e-8)
    target=torch.tensor((y-ymean)/yscale,dtype=torch.float32)
    tensor=torch.from_numpy(values)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(SEED);losses=[]
    for epoch in range(8):
        total=0.
        order=rng.permutation(len(y))
        for start in range(0,len(y),1024):
            ix=order[start:start+1024]
            optimizer.zero_grad()
            loss=nn.functional.mse_loss(model(tensor[ix]),target[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach())*len(ix)
        losses.append(total/len(y))
    model.eval()
    meta.update(epochs=8,train_normalized_mse=losses,ymean=ymean,yscale=yscale,
                parameter_count=sum(p.numel() for p in model.parameters()))
    return (model,mean,scale,ymean,yscale),meta


def predict_sequence(model,x,neural=False):
    fitted,mean,scale,ym,ys=model
    values=np.clip((x-mean)/scale,-20,20).astype('float32')
    if not neural:
        return fitted.predict(values.reshape(len(x),-1))
    import torch
    with torch.no_grad():
        return np.concatenate([fitted(torch.from_numpy(values[k:k+2048])).numpy() for k in range(0,len(x),2048)])*ys+ym


def matrix(table,name):
    group = name.split('_')[1] if name.startswith(('R_','T_')) else 'ALL'
    if name in CONTROLS:
        fields=list(r.MODELS['perp_flow' if name.endswith('PERP') else 'spot_pressure'])
    else:
        fields=list(r.MODELS['perp_flow']) if name=='L_H3' else data.feature_groups()[group]
    columns=[]
    for f in fields:
        v=table[f].to_numpy()
        # Diagnostic delays only cross-market/perpetual information, not spot.
        if name.endswith('_D') and (f.startswith(('perp_','cross_','premium_','weighted_premium_'))):
            v=data.lag(v,2)
        columns.append(v)
    return np.column_stack(columns),fields


def fit_predict(name,x,y,valid,*,times=None,study_start=None,outer_start=None,spread=None,valid_spread=None,features=None):
    began=time.perf_counter();probability=None
    unclipped=tuple(i for i,f in enumerate(features or []) if f in r.MODELS['perp_flow'])
    if name.startswith(('R_','T_')):
        clip=Clip.fit(x,unclipped)
        train,test=clip.apply(x),clip.apply(valid)
        fitted=ce.fit_tree(train,y) if name.startswith('T_') else r.fit_ridge(train,y)
        prediction=ce.predict_tree(fitted,test) if name.startswith('T_') else fitted.predict(test)
        meta=dict(clip_low=clip.low.tolist(),clip_high=clip.high.tolist(),clip_active=clip.active.tolist(),
                  parameters=ce.TREE if name.startswith('T_') else old.serialise(fitted))
        model=(fitted,clip)
    elif name in ('SEQ_RIDGE','CNN_GRU'):
        model,meta=fit_sequence(x,y,neural=name=='CNN_GRU')
        prediction=predict_sequence(model,valid,neural=name=='CNN_GRU')
    else:
        classification=name.startswith('C')
        params={};search=None
        if name=='L_EXTRA':params['extra_trees']=True
        if name in ('L_TUNE','C_TUNE'):
            params,search=tune_lgb(x,y,times,study_start,outer_start,spread,classification,unclipped)
        multiplier=2. if name=='C20' else 1.5
        labels=cost_labels(y,spread,multiplier) if classification else None
        model,meta=fit_lgb(x,y,params=params,labels=labels,unclipped=unclipped)
        prediction,probability=predict_lgb(model,valid)
        if search is not None:meta['nested_search']=search
        if classification:meta['multiplier']=multiplier
    meta['fit_predict_seconds']=time.perf_counter()-began
    if not np.isfinite(prediction).all():raise ValueError('Non-finite predictions')
    return prediction,probability,meta,model
