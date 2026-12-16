from build import *
from zipfile import ZipFile,ZIP_DEFLATED
a=read(out/'summary.csv');b=read(out/'offline.csv')
assert len(a)==10 and len(b)==5 and all(int(i['changed_rows'])==0 for i in b)
r=np.load(out/'rankings.npz')
g=read(out/'gallery.csv')
labels=read(root/'data/annotations/qrels.csv')
qs=read(root/'data/annotations/queries.csv')
assert len(r.files)==360
for row in a:
 n=int(row['size']);scores=[]
 for q in qs:
  k=q['query_id'];rel={v['image_id'] for v in labels if v['query_id']==k and v['relevant']=='1'}
  ix=r[f"{n}_{row['mode']}_{k}"]
  assert sorted(ix.tolist())==list(range(n))
  mask=np.array([g[i]['image_id'] in rel for i in ix])
  scores.append([mask[0],sum(mask[:5]),sum(mask[:20])/10,np.mean((mask.cumsum()/np.arange(1,n+1))[mask])])
 x=np.mean(scores,axis=0)
 assert np.allclose(x,[int(row['top1'])/36,int(row['hits5'])/36,float(row['recall20']),float(row['mAP'])])
html='''<!doctype html><meta charset=utf-8><title>图库扩展实验</title><style>body{margin:4% auto;max-width:1000px;padding:0 3%;font:16px/1.65 "Microsoft YaHei",sans-serif;color:#173350}h1,h2{line-height:1.3;color:#064687}h2{font-size:21px;margin-top:26px}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}th,td{padding:8px;border-bottom:1px solid #b9cfe1}th{background:#084782;color:white}tr:last-child{background:#e4f4fb;font-weight:bold}small{color:#46627b}strong{color:#006759}@media print{body{font-size:10pt}th,td{padding:4px}}</style>
<h1>图库扩展实验</h1>
<p>图库从 120 张扩至 5000 张后，几何重排的首位命中从 36 次降至 31 次。<strong>5 次误检中有 4 次在初排前 20 名就找不到正确目标。</strong>这限制了几何验证能挽回的结果。</p>
<h2>图库越大，正确图片越难进入候选集</h2>
<small>每行同一批 36 次查询。斜线左右分别为初排和几何重排，候选召回率按 360 个相关图对计算。</small>
<table><tr><th>图库张数</th><th>首位命中次数</th><th>前五查准率</th><th>mAP</th><th>前 20 召回率</th></tr>'''
for u,v in zip(a[::2],a[1::2]):
 html+=f"<tr><td>{u['size']}</td><td>{u['top1']} / {v['top1']}</td>"+''.join(f"<td>{float(u[k]):.2%} / {float(v[k]):.2%}</td>" for k in ['precision5','mAP'])+f"<td>{float(u['recall20']):.2%}</td></tr>"
html+='''</table><p>5000 张时，重排把前五名中的相关结果从 139 个提高到 149 个，共 180 个位置。mAP 按完整排名计算，每次查询取 10 张相关图所在位置的查准率均值，再对 36 次查询取平均。重排只改变前 20 名的顺序。</p>
<h2>固定词典下的离线建库与在线查询</h2><table><tr><th>图库张数</th><th>离线建库（秒）</th><th>初排（毫秒）</th><th>含重排（毫秒）</th><th>验证增量（毫秒）</th></tr>'''
for u,v,w in zip(a[::2],a[1::2],b):
 t=float(u['online_ms']);s=float(v['online_ms'])
 html+=f"<tr><td>{u['size']}</td><td>{float(w['offline_s']):.2f}</td><td>{t:.2f}</td><td>{s:.2f}</td><td>{s-t:.2f}</td></tr>"
html+='''</table><small>离线按 8 个工作线程从原图分段累计提取和编码，加上各档模型构建，不含词典训练、图片导出和缓存写盘。重新计算的 5000 行词频与评测输入完全一致。在线为单轮均值，含模型校验、查询特征提取、编码和排序，重排另含验证。各档开始清空应用特征缓存。时间受系统负载影响。</small>
<h2>5 次首位错误发生在哪一步？</h2>
<p>4 次海报查询的前 20 名全部是干扰图。poster_01_q02、poster_01_q03、poster_02_q03、poster_03_q03 的第一张相关图分别排第 375、338、50、238 名。即使补验到第 25 名也无法找回。另一次包装查询 package_01_q02 的正确图片排在第 4、7、11 名，均未通过验证。两次海报查询的错误首位甚至通过了几何验证。</p>
<h2>实验范围与复现条件</h2>
<p>固定原图库 120 张、12 个目标与 36 张原始正查询。将本地 Food500Cap 测试集按种子 42 打乱，按文件 SHA-256 去重，依次加入 380、880、1880、4880 张食物照片。按数据集类别视为无关，未经逐张人工复核。实验衡量跨类别干扰，不代表相似封面检索或库外拒识，也不能直接与论文基准比较。</p>
<p>沿用原图库训练的 256 词词典，每档重算 IDF，固定前 20 张验证，关闭补验和双向匹配。Lowe 比值阈值 0.75，重投影阈值 4 像素，至少 8 对内点且内点率不低于 40%。Intel Core i7-14650HX，Python 3.11.9，OpenCV 5.1.0，NumPy 2.4.6，在线 4 个验证线程、8 个 OpenCV 线程。</p>'''
(out/'实验分析.html').write_text(html,encoding='utf8')
