from pathlib import Path
import hashlib
import json
import sys
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, f1_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ket_qua_tong_hop' / 'phan_tich_bo_sung'
MODELS = ['TF-IDF + LR', 'BiLSTM', 'CNN', 'Context-Aware BiLSTM', 'Sequence-only', 'Context-only']
# Fixed reference values from the original run (scripts 32, 46).
# The script refuses to silently mix a different set of samples or models.
SPEC = {
    'OWASP': ('owasp_test_predictions.csv', 407, 217, [.908686,.805139,.997691,.930788,.874109,.770925]),
    'Guo': ('external_datasets/guo_test_predictions.csv',807,445,[.667237,.225508,.703642,.339806,.013333,.632653]),
    'Juliet': ('external_datasets/juliet_test_predictions.csv',181,102,[.714286,.187500,.704545,.463768,0,.589372]),
    'CrossVul': ('external_datasets/crossvul_test_predictions.csv',60,26,[.542857,.307692,.595238,.358974,0,.408163]),
}

def check(condition, message):
    if not condition:
        raise ValueError(message)

def scope_mask(s):
    a = s.astype(str).str.strip().str.lower()
    check(a.isin(['true','false','1','0']).all(), 'Invalid in_scope field')
    return a.isin(['true','1'])

def counts(y,p):
    return confusion_matrix(y,p,labels=[0,1]).ravel()

def scores(c):
    tn,fp,fn,tp=np.moveaxis(np.asarray(c,dtype=float),-1,0)
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=(2*tp+fp+fn)>0)
    # All bootstrap draws used below contain both classes.
    tpr=np.divide(tp,tp+fn,out=np.zeros_like(tp),where=tp+fn>0)
    fpr=np.divide(fp,fp+tn,out=np.zeros_like(fp),where=fp+tn>0)
    return f1, (1+tpr-fpr)/2

def read_predictions(dataset, spec):
    file,n,npos,expected=spec
    p=ROOT/file
    df=pd.read_csv(p)
    print('\n',dataset,':',len(df),'rows; columns:',list(df.columns))
    required={'model','actual','predicted','probability'}
    if dataset != 'OWASP':
        required.update({'sample_id', 'code_key'})
        if dataset == 'Juliet':
            required.add('cwe')
        else:
            required.add('in_scope')
    else:
        required.add('test_name')
    check(required.issubset(df.columns),f'{file}: missing {required-set(df.columns)}')
    check(set(df['model'].unique())==set(MODELS),f'{file}: model names differ')
    for col in ['actual','predicted','probability']:
        df[col]=pd.to_numeric(df[col],errors='raise')
        check(np.isfinite(df[col]).all(),f'{file}: invalid {col}')
    check(df.actual.isin([0,1]).all() and df.predicted.isin([0,1]).all(), 'Invalid binary labels')
    check(df.probability.between(0,1).all(), 'Scores are not probabilities')
    # Verify predicted labels against the fixed threshold (allow tiny serialization error).
    mismatches=(df.predicted != (df.probability>=.5).astype(int)) & ((df.probability-.5).abs()>1e-7)
    check(not mismatches.any(),f'{file}: recorded predictions disagree with threshold 0.5')
    if dataset != 'OWASP':
        if dataset == 'Juliet':
            # Script 41 contains only the seven CWE types selected in script 39.
            # Its prediction CSV does not contain in_scope. Verify this using CWE.
            allowed = {327, 328, 614, 643, 78, 89, 90}
            cwe = df['cwe'].astype(str).str.strip().str.upper()
            cwe = cwe.str.replace(r'^CWE[-_ ]?', '', regex=True)
            cwe = pd.to_numeric(cwe, errors='coerce')
            check(cwe.notna().all() and set(cwe.unique()) == allowed,
                  f'{file}: unexpected Juliet CWE values')
            if 'in_scope' in df.columns:
                check(scope_mask(df['in_scope']).all(), f'{file}: inconsistent Juliet scope')
            print('Juliet: all rows verified in-scope by CWE; no in_scope column required.')
        else:
            df = df.loc[scope_mask(df['in_scope'])].copy()
        check(df.code_key.notna().all() and df.sample_id.notna().all(), 'Missing sample/code identifiers')
    key='test_name' if dataset=='OWASP' else 'code_key'
    parts={}
    for i,model in enumerate(MODELS):
        part=df.loc[df.model.eq(model)].copy()
        if dataset!='OWASP':
            check(not (part.groupby(key).actual.nunique()>1).any(),f'{dataset}: conflicting labels for code_key')
            part=part.drop_duplicates(key,keep='first')
        check(not part[key].duplicated().any(),f'{dataset}: duplicate IDs in {model}')
        check(len(part)==n and part.actual.sum()==npos,f'{dataset}: wrong sample counts for {model}')
        value=f1_score(part.actual,part.predicted,zero_division=0)
        check(abs(value-expected[i])<1.1e-6,f'{dataset}: F1 does not reproduce original run for {model}: {value}')
        parts[model]=part.set_index(key).sort_index()
    first=parts[MODELS[0]]
    for model,part in parts.items():
        check(part.index.equals(first.index) and np.array_equal(part.actual,first.actual),f'{dataset}: different samples or labels between models')
    return parts

def main():
    # Validate everything before producing any result.
    data={d:read_predictions(d,s) for d,s in SPEC.items()}
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams['font.family']='DejaVu Sans'
    rows=[]; thresholds=[]
    for dataset,parts in data.items():
        fig_r,ax_r=plt.subplots(figsize=(8,6))
        fig_p,ax_p=plt.subplots(figsize=(8,6))
        npos=SPEC[dataset][2]; n=SPEC[dataset][1]
        ax_r.plot([0,1],[0,1],ls='--',color='gray',label='Random ranking')
        ax_p.axhline(npos/n,ls='--',color='gray',label=f'Positive prevalence: {npos/n:.3f}')
        for model,part in parts.items():
            y=part.actual.to_numpy(); p=part.probability.to_numpy(); pred=part.predicted.to_numpy()
            auroc=roc_auc_score(y,p); ap=average_precision_score(y,p)
            tn,fp,fn,tp=counts(y,pred); f1,ba=scores([tn,fp,fn,tp])
            rows.append(dict(dataset=dataset,model=model,samples=n,positive=npos,roc_auc=auroc,average_precision=ap,ap_baseline=npos/n,f1_at_05=float(f1),ba_at_05=float(ba),predicted_positive_rate=(tp+fp)/n,TP=int(tp),TN=int(tn),FP=int(fp),FN=int(fn)))
            fpr,tpr,_=roc_curve(y,p); precision,recall,_=precision_recall_curve(y,p)
            ax_r.plot(fpr,tpr,label=f'{model} ({auroc:.3f})')
            ax_p.plot(recall,precision,label=f'{model} ({ap:.3f})')
            # Descriptive sensitivity only. Do not choose an operating threshold on test data.
            for t in [.1,.25,.5,.75,.9]:
                c=counts(y,(p>=t).astype(int)); a,b=scores(c)
                tn,fp,fn,tp=c
                thresholds.append(dict(dataset=dataset,model=model,threshold=t,f1=float(a),balanced_accuracy=float(b),recall=tp/(tp+fn),fpr=fp/(fp+tn)))
        for fig,ax,kind,xlabel,ylabel in [(fig_r,ax_r,'ROC','False positive rate','True positive rate'),(fig_p,ax_p,'PR','Recall','Precision')]:
            ax.set(xlabel=xlabel,ylabel=ylabel,xlim=(0,1),ylim=(0,1.02),title=f'{dataset} | fixed checkpoint | n={n}')
            ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best');fig.tight_layout();fig.savefig(OUT/f'{dataset}_{kind}.png',dpi=200);plt.close(fig)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'01_roc_ap.csv',index=False)
    pd.DataFrame(thresholds).to_csv(OUT/'02_threshold_sensitivity.csv',index=False)
    print('\nROC-AUC, AP (not PR trapezoidal AUC):')
    print(result[['dataset','model','roc_auc','average_precision','ap_baseline','predicted_positive_rate']].to_string(index=False,float_format=lambda x:f'{x:.6f}'))

    # Paired bootstrap resamples OWASP similarity groups, not individual rows.
    # Confidence intervals conditional on one fitted checkpoint and one test set;
    # they do not quantify training-seed variability.
    parts=data['OWASP']; first=parts[MODELS[0]]
    if 'group_id' in first.columns:
        group=first.group_id
        for model,part in parts.items():
            check('group_id' in part and part.group_id.equals(group),f'OWASP: mismatched group_id for {model}')
    else:
        meta=pd.read_csv(ROOT/'owasp_test_v3.csv').set_index('test_name')
        check(meta.index.is_unique,'OWASP Test metadata has duplicate names')
        group=meta['group_id'].reindex(first.index)
    check(group.notna().all(),'OWASP group IDs missing')
    gid,groups=pd.factorize(group,sort=True)
    G=len(groups); n=len(first)
    check(G>1,'Need multiple groups for group bootstrap')
    matrix=np.zeros((len(MODELS),G,4),dtype=np.int64)
    for i,model in enumerate(MODELS):
        a=parts[model].actual.to_numpy(dtype=int)
        b=parts[model].predicted.to_numpy(dtype=int)
        np.add.at(matrix[i],(gid,2*a+b),1)
    rng=np.random.default_rng(2026)
    # Common group weights for every model in each resample.
    weights=rng.multinomial(G,np.full(G,1/G),size=2000)
    boot=np.einsum('bg,mgc->bmc',weights,matrix)
    valid=((boot[:,0,0]+boot[:,0,1])>0)&((boot[:,0,2]+boot[:,0,3])>0)
    boot=boot[valid]; bf,bb=scores(boot); pf,pb=scores(matrix.sum(axis=1))
    full=MODELS.index('Context-Aware BiLSTM'); ci=[]
    for i,model in enumerate(MODELS):
        for metric,point,draw in [('F1',pf,bf),('BA',pb,bb)]:
            lo,hi=np.quantile(draw[:,i],[.025,.975])
            ci.append(dict(model=model,comparison='absolute',metric=metric,estimate=point[i],ci_low=lo,ci_high=hi,groups=G,replicates=len(boot)))
            if i!=full:
                delta=draw[:,full]-draw[:,i];lo,hi=np.quantile(delta,[.025,.975])
                ci.append(dict(model=model,comparison='Full minus model',metric=metric,estimate=point[full]-point[i],ci_low=lo,ci_high=hi,groups=G,replicates=len(boot)))
    pd.DataFrame(ci).to_csv(OUT/'03_owasp_group_bootstrap.csv',index=False)
    print('\nOWASP paired cluster bootstrap (conditional 95% percentile intervals):')
    print(pd.DataFrame(ci).to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    # Record versions and hashes of input prediction files. Never hash or modify a secret file.
    manifest={'python':sys.version,'platform':platform.platform(),'packages':{k:version(k) for k in ['numpy','pandas','scikit-learn','matplotlib','torch']},'bootstrap_seed':2026,'threshold_original':.5,'files':{}}
    for file,*_ in SPEC.values():
        path=ROOT/file;manifest['files'][file]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ['vocab.json','context_config.json','input_config.json','owasp_test_v3.csv','cnn_best.pt','bilstm_fast_best.pt','tfidf_lr_model.joblib','ablation_seq_best.pt','ablation_ctx_best.pt','context_bilstm_best.pt']:
        path=ROOT/name
        if path.is_file():manifest['files'][name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT/'04_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nSaved to:',OUT)
    print('No models retrained. No threshold chosen from test data.')

if __name__=='__main__':
    main()
