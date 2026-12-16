"""在项目根目录运行。--setup 创建分类目录，--check 仅核对，--run 正式评测。"""
from pathlib import Path
from collections import Counter
from statistics import mean
from datetime import datetime
import csv, hashlib, sys, json

root = Path.cwd()
src = root / 'src'
sys.path.insert(0, str(src))
base = root / 'data/generalization'
groups = ['occlusion','lowlight','blur']
exts = {'.jpg','.jpeg','.png','.bmp','.webp'}

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()

def require(ok, msg):
    if not ok:
        raise SystemExit(msg)

def report(out, manifest):
    rows = read(out/'queries.csv')
    ranks = read(out/'rankings.csv')
    require(not any(r['status'].startswith('cache_') for r in ranks),'候选缓存异常，不能用于正式统计，请检查索引')
    byid = {q['query_id']:q for q in manifest}
    require(Counter((r['query_id'],r['mode']) for r in rows)==Counter((q,m) for q in byid for m in ('off','on')), '初排或重排记录缺失或重复')
    details = []
    for r in rows:
        q=byid[r['query_id']]
        r['group']=q['group']
        r['target_id']=q['target_id']
        r['relative_path']=q['relative_path']
        details.append(r)
    write(out/'details.csv',details)
    summary=[]
    for group in groups+['all_positive']:
        for mode in ['off','on']:
            part=[r for r in rows if r['mode']==mode and (group=='all_positive' or r['group']==group)]
            if not part: continue
            n=len(part)
            hit=sum(int(r['top1']) for r in part)
            five=sum(round(float(r['precision_at_5'])*5) for r in part)
            ms=mean(float(r['online_ms']) for r in part)
            empty=sum(r['query_status']=='no_features' for r in part)
            record=dict(group=group,mode=mode,n=n,top1_hits=hit,top1=hit/n,
                hits_at_5=five,precision_at_5=five/(5*n),
                mAP=sum(float(r["ap"]) for r in part)/n,
                no_features=empty,mean_online_ms=ms)
            summary.append(record)
            result=f'Top-1 {hit}/{n} ({hit/n:.2%})   P@5 {five}/{5*n} ({five/(5*n):.2%})'
            print(group,mode,result,f'平均 {ms:.2f} ms，无特征 {empty}')
    write(out/'by_group.csv',summary)

def check_slots(files, targets):
    expected = {(g,t) for g in groups for t in targets}
    counts = Counter()
    for p in files:
        parts = p.relative_to(base).parts
        require(len(parts)==3 and tuple(parts[:2]) in expected and p.suffix.lower() in exts
                and p.resolve().is_relative_to(base.resolve()), f'格式或目录错误 {p}')
        counts[tuple(parts[:2])] += 1
    issues = [f'{g}/{t} 有 {counts[g,t]} 张' for g,t in sorted(expected) if counts[g,t]!=1]
    require(not issues, '每个目标每种条件各需 1 张。请检查以下目录：\n'+'\n'.join(issues))

def main():
    require((src/'image_retrieval/evaluate.py').is_file(),'请先进入 D:\\image-recognition')
    action=sys.argv[1] if len(sys.argv)>1 else '--check'
    require(action in ('--setup','--check','--run'),'请选择 --setup、--check 或 --run')
    gl=read(root/'data/annotations/gallery.csv')
    targets=sorted({g['target_id'] for g in gl})
    require(len(targets)==12 and len(set(g['image_id'] for g in gl))==120 and
            all(v==10 for v in Counter(g['target_id'] for g in gl).values()),'图库清单与正式实验不一致')
    if action=='--setup':
        for group in groups:
            for t in targets: (base/group/t).mkdir(parents=True,exist_ok=True)
        print('已准备目录',base)
        return
    files=sorted(p for p in base.rglob('*') if p.is_file() and p.name.lower() not in ('thumbs.db','desktop.ini','.ds_store') and not p.name.startswith('._'))
    check_slots(files,targets)
    from image_retrieval.config import load_config
    from image_retrieval.evaluate import evaluate
    import cv2,numpy as np
    cfg=load_config(root/'configs/experiments/k256.json')
    idx=root/'cache/a_k256/index'
    meta=json.loads((idx/'metadata.json').read_text(encoding='utf-8-sig'))
    require(cfg==meta['config'] and cfg['vocabulary']['size']==256 and cfg['retrieval']['candidate_count']==20
            and set(meta['feature_cache'])=={g['image_id'] for g in gl},'配置、索引或图库标识与原实验不符')
    seen={value:key for key,value in meta['source_hashes'].items()}
    for q in read(root/'data/annotations/queries.csv'):
        seen[digest(root/q['relative_path'])]=q['relative_path']
    manifest,labels=[],[]
    for p in files:
        group,t,_=p.relative_to(base).parts
        sha=digest(p)
        require(sha not in seen,f'发现相同文件 {p} 与 {seen.get(sha)}')
        seen[sha]=str(p)
        require(cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR) is not None,f'无法读取 {p}')
        qid=f'{t}_{group}'
        manifest.append(dict(query_id=qid,relative_path=p.relative_to(root).as_posix(),group=group,target_id=t,sha256=sha))
        labels.extend(dict(query_id=qid,image_id=g['image_id'],relevant=int(g['target_id']==t)) for g in gl)
    for group in groups:
        sub=[q for q in manifest if q['group']==group]
        print(group,len(sub),dict(Counter(q['target_id'] for q in sub)))
    print('36 张文件可读，未发现字节重复。请按实物确认目录标签。')
    if action=='--check':return
    out=root/'results/generalization'/datetime.now().strftime('k256_%Y%m%d_%H%M%S')
    ann=out/'annotations'
    ann.mkdir(parents=True)
    write(ann/'queries.csv',manifest)
    write(ann/'qrels.csv',labels)
    print('本轮结果目录',out)
    evaluate(ann/'queries.csv',ann/'qrels.csv',idx,cfg,out)
    report(out,manifest)

if __name__=='__main__':
    main()
