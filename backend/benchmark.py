"""Warm, blockwise exact scan versus persisted semantic-tree benchmark."""
import argparse,csv,json,platform,statistics,time,tracemalloc
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
QUERIES=['pdf chatbot retrieval chunking','error code proxy connection reset','python generator memory explanation','quiet weekend kyoto travel','cosine distance normalized vectors','settings panel mobile simplify','vegetarian high protein lunch','rewrite introduction clearer']
def pct(v,p):return float(np.percentile(v,p)) if v else 0.0
def exact_topk(vecs,ids,q,k=10,block=8192):
 best=[]
 for start in range(0,len(vecs),block):
  stop=min(len(vecs),start+block); d=np.sum((np.asarray(vecs[start:stop])-q)**2,axis=1)
  best.extend((float(d[j]),ids[start+j]['message_id'],ids[start+j]['vector_id']) for j in range(len(d)))
  best.sort(key=lambda x:(x[0],x[1],x[2]));best=best[:k]
 return best
def main():
 p=argparse.ArgumentParser();p.add_argument('--index-dir',default='data');p.add_argument('--output-dir',default='reports');p.add_argument('--repeats',type=int,default=5);a=p.parse_args()
 import os
 os.environ['RECALLTREE_DATA_DIR']=str(Path(a.index_dir).resolve())
 from backend import main as m
 store=m.IndexStore(a.index_dir,m.DEFAULT_ENCODER)
 if store.private:raise SystemExit('Temporary upload indexes cannot be benchmarked.')
 m.init(seed_demo=False,store=store);index=m.load_index(store)
 vecs,ids=index['vectors'],index['ids'];encoder=index['manifest']['encoder'];queries=[];embed_times=[]
 for q in QUERIES:
  t=time.perf_counter();queries.append(m.embed(q,encoder));embed_times.append((time.perf_counter()-t)*1000)
 tracemalloc.start(); exact_results=[]; exact_times=[]
 for q in queries:
  exact_topk(vecs,ids,q)
  times=[]
  for _ in range(max(1,a.repeats)):
   t=time.perf_counter();res=exact_topk(vecs,ids,q);times.append((time.perf_counter()-t)*1000)
  exact_results.append(res);exact_times.append(times)
 rows=[{'method':'Exact Semantic (blockwise)','leaf_budget':None,'recall_at_10':1.0,'p50_retrieval_ms':pct([pct(x,50) for x in exact_times],50),'p95_retrieval_ms':pct([v for ts in exact_times for v in ts],95),'mean_vectors_scored':len(vecs)}]
 rebuild_times=[];rebuild_recalls=[];rebuild_scores=[];c=m.db(store)
 for q,exact in zip(queries,exact_results):
  m.get_vectors(c);times=[];last=[];last_trace=None
  for _ in range(max(1,a.repeats)):
   t=time.perf_counter();ids_db,vecs_db=m.get_vectors(c);last,last_trace=m.tree_search(vecs_db,ids_db,q,10,0);times.append((time.perf_counter()-t)*1000)
  rebuild_times.extend(times);rebuild_scores.append(last_trace['vectors_scored']);truth={x[1] for x in exact};rebuild_recalls.append(len(truth&{x[1] for x in last})/max(1,len(truth)))
 c.close();rows.append({'method':'Tree rebuild baseline (SQLite load + build)','leaf_budget':'unbounded','recall_at_10':float(np.mean(rebuild_recalls)),'p50_retrieval_ms':pct(rebuild_times,50),'p95_retrieval_ms':pct(rebuild_times,95),'mean_vectors_scored':float(np.mean(rebuild_scores))})
 for budget in [1,4,8,16,0]:
  latencies=[];recalls=[];scores=[]
  for q,exact in zip(queries,exact_results):
   m.tree_search(vecs,ids,q,10,budget,nodes=index['nodes'],root=index['root'])
   trial=[]; got=[]
   for _ in range(max(1,a.repeats)):
    t=time.perf_counter();got,tr=m.tree_search(vecs,ids,q,10,budget,nodes=index['nodes'],root=index['root']);trial.append((time.perf_counter()-t)*1000)
   latencies.extend(trial);scores.append(tr['vectors_scored']);truth={x[1] for x in exact};found={x[1] for x in got};recalls.append(len(truth&found)/max(1,len(truth)))
  rows.append({'method':'Semantic Tree','leaf_budget':budget or 'unbounded','recall_at_10':float(np.mean(recalls)),'p50_retrieval_ms':pct(latencies,50),'p95_retrieval_ms':pct(latencies,95),'mean_vectors_scored':float(np.mean(scores))})
 _,peak_python=tracemalloc.get_traced_memory();tracemalloc.stop()
 try:
  import psutil
  memory=psutil.Process().memory_info();peak_process=getattr(memory,'peak_wset',memory.rss)
 except Exception:
  peak_process=None
  if os.name=='nt':
   try:
    import ctypes
    class Counters(ctypes.Structure):_fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
    counters=Counters();counters.cb=ctypes.sizeof(counters);kernel=ctypes.WinDLL('kernel32',use_last_error=True);psapi=ctypes.WinDLL('psapi',use_last_error=True);kernel.GetCurrentProcess.restype=ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong];psapi.GetProcessMemoryInfo.restype=ctypes.c_int
    if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):peak_process=int(counters.PeakWorkingSetSize)
   except Exception:pass
 active_dir=Path(a.index_dir)/'indexes'/index['generation'];artifact_bytes=sum(f.stat().st_size for f in active_dir.glob('*') if f.is_file());db_bytes=sum(f.stat().st_size for f in Path(a.index_dir).glob('recalltree.sqlite3*') if f.is_file())
 report={**index['manifest'],'kind':'real' if index['manifest'].get('dataset') not in ('Synthetic demo','Synthetic') else 'synthetic','created_at':datetime.now(timezone.utc).isoformat(),'messages':index['manifest']['messages'],'vectors':len(vecs),'encoder':encoder,'hardware':platform.platform(),'warm':True,'query_count':len(queries),'repeats':a.repeats,'query_embedding_p50_ms':pct(embed_times,50),'query_embedding_p95_ms':pct(embed_times,95),'retrieval':rows,'peak_python_memory_bytes':peak_python,'peak_process_memory_bytes':peak_process,'index_disk_bytes':artifact_bytes+db_bytes,'artifact_disk_bytes':artifact_bytes,'database_disk_bytes':db_bytes,'tree_persisted_before_benchmark':True}
 out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);stamp=time.strftime('%Y%m%d-%H%M%S');(out/f'benchmark-{stamp}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 with (out/f'benchmark-{stamp}.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 store.close()
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
