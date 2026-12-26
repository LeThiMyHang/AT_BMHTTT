from pathlib import Path
from collections import defaultdict
import hashlib, json, re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ket_qua_tong_hop' / 'kiem_toan_50'
KEYWORDS = set('abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for goto if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while true false null'.split())
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_$][A-Za-z0-9_$]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||\+\+|--|[^\s]')

def skeleton(code):
    tokens=[]
    for t in TOKEN.findall(code):
        if t in KEYWORDS: tokens.append(t)
        elif t.startswith(('"', "'")): tokens.append('LITERAL')
        elif t[0].isdigit(): tokens.append('NUMBER')
        elif re.fullmatch(r'[A-Za-z_$][A-Za-z0-9_$]*',t): tokens.append('ID')
        else: tokens.append(t)
    return tokens

def shingles(code, mode):
    if mode=='char5': seq=code
    else: seq=skeleton(code)
    if len(seq)<5: return {tuple(seq)}
    return {tuple(seq[i:i+5]) for i in range(len(seq)-4)} if mode!='char5' else {seq[i:i+5] for i in range(len(seq)-4)}

def matrix(codes, mode):
    # Dictionary only indexes exact set elements; it does not estimate frequencies
    # or assign learned weights. All shingles have weight one.
    ids={}; ix=[]; ptr=[0]
    for s in codes:
        row=sorted(ids.setdefault(k,len(ids)) for k in shingles(s,mode))
        ix.extend(row); ptr.append(len(ix))
    return csr_matrix((np.ones(len(ix),dtype=np.int32),np.array(ix,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=(len(codes),len(ids)))

def audit(df, mode):
    M=matrix(df.clean_code.tolist(),mode); size=np.diff(M.indptr)
    rows=[]; nearest=[]
    for a,b in [('train','val'),('train','test'),('val','test')]:
        ia=np.flatnonzero(df.split.to_numpy()==a); ib=np.flatnonzero(df.split.to_numpy()==b)
        counts={0.8:0,0.9:0,0.95:0,1.0:0}; affected={x:set() for x in counts}; max_j=0.0
        for start in range(0,len(ib),32):
            j=ib[start:start+32]; inter=(M[j] @ M[ia].T).toarray(); union=size[j,None]+size[ia][None,:]-inter
            sim=np.divide(inter,union,out=np.zeros(inter.shape,dtype=float),where=union>0)
            max_j=max(max_j,float(sim.max()))
            for t in counts:
                mask=sim>=t; counts[t]+=int(mask.sum()); affected[t].update(j[mask.any(axis=1)].tolist())
            for k,target in enumerate(j):
                n=int(sim[k].argmax()); source=ia[n]
                nearest.append({'representation':mode,'source_split':a,'target_split':b,'source':df.test_name.iloc[source],'target':df.test_name.iloc[target],'jaccard':float(sim[k,n]),'same_label':bool(df.label.iloc[source]==df.label.iloc[target])})
        for t in counts:
            rows.append({'representation':mode,'source_split':a,'target_split':b,'threshold':t,'cross_split_pairs':counts[t],'target_samples_with_match':len(affected[t]),'target_samples':len(ib),'max_jaccard':max_j})
    return rows,nearest

def verify_manifest():
    path=ROOT/'ket_qua_tong_hop'/'phan_tich_bo_sung'/'04_manifest.json'
    if not path.is_file(): return pd.DataFrame([{'file':str(path),'status':'manifest_missing'}])
    manifest=json.loads(path.read_text(encoding='utf-8')); rows=[]
    for name,expected in manifest['files'].items():
        p=(ROOT/name).resolve()
        if ROOT not in p.parents: raise ValueError('Manifest path outside project: '+name)
        if not p.is_file(): actual=''; status='missing'
        else:
            with p.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
            status='match' if actual==expected else 'different'
        rows.append({'file':name,'status':status,'expected_sha256':expected,'actual_sha256':actual})
    return pd.DataFrame(rows)

def main():
    frames=[]
    for part,n in [('train',1949),('val',380),('test',407)]:
        df=pd.read_csv(ROOT/f'owasp_{part}_v3.csv'); required={'test_name','clean_code','label','group_id'}
        if not required.issubset(df.columns) or len(df)!=n or df.clean_code.isna().any(): raise ValueError(f'Invalid {part} V3 input')
        df['split']=part;frames.append(df)
    df=pd.concat(frames,ignore_index=True)
    if df.test_name.duplicated().any() or df.groupby('group_id').split.nunique().max()!=1: raise ValueError('Unexpected V3 overlap')
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]; nearest=[]
    for mode in ['char5','lexical_skeleton5']:
        print('AUDIT',mode,flush=True); a,b=audit(df,mode); rows+=a;nearest+=b
    result=pd.DataFrame(rows); result.to_csv(OUT/'01_cross_split_jaccard.csv',index=False)
    pd.DataFrame(nearest).to_csv(OUT/'02_nearest_cross_split.csv',index=False)
    hashes=verify_manifest(); hashes.to_csv(OUT/'03_manifest_verification.csv',index=False)
    print(result.to_string(index=False)); print('\nMANIFEST'); print(hashes[['file','status']].to_string(index=False))
    print('\nSaved:',OUT); print('No retraining; no split or checkpoint changes. Structural matches are lexical proxies, not proof of shortcut learning.')

if __name__=='__main__': main()
