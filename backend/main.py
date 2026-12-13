from __future__ import annotations
import json, os, re, sqlite3, time, hashlib, heapq, math, uuid
from functools import lru_cache
from pathlib import Path
from typing import Any
from contextlib import closing, contextmanager
from backend.storage import IndexStore
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File, Request, Response, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT=Path(__file__).resolve().parents[1]
DIM=384
TOKEN_RE=re.compile(r"[^\W_]+",re.UNICODE)
DEFAULT_ENCODER=os.getenv('RECALLTREE_EMBEDDING_MODEL') or 'hashing-v1'
PUBLIC_STORE=IndexStore(os.getenv('RECALLTREE_DATA_DIR', ROOT/'data'), DEFAULT_ENCODER)
MODES=['Exact Keywords','Ranked Keywords','Semantic Tree','Exact Semantic','Hybrid']
SYNTH=[
('PDF chatbot retrieval','I improved my PDF chatbot retrieval by chunking documents by heading, adding overlap, and measuring recall at ten.','assistant','2025-02-08T14:20:00Z'),('PDF chatbot retrieval','The retriever was missing tables. I parsed pages separately and used metadata filters for document section.','user','2025-02-08T14:18:00Z'),('PDF chatbot retrieval','Changing the embedding model helped less than fixing chunk boundaries and reranking the top twenty passages.','assistant','2025-02-08T14:22:00Z'),('API debugging','Why does request 7f3a return HTTP 429 after a successful login?','user','2025-03-02T09:00:00Z'),('API debugging','Error E_CONN_RESET appears when the proxy closes the upstream connection. Check keepalive timeout.','assistant','2025-03-02T09:03:00Z'),('Travel planning','Plan a quiet weekend in Kyoto with museums, a morning walk, and vegetarian lunch options.','user','2025-04-11T11:00:00Z'),('Travel planning','Start at the Philosopher’s Path before the crowds, then visit the garden and find a tofu lunch nearby.','assistant','2025-04-11T11:10:00Z'),('Python','Can you explain why a Python generator uses less memory than a list?','user','2025-05-05T13:04:00Z'),('Python','A generator yields one value at a time, so it does not need to hold the full sequence in memory.','assistant','2025-05-05T13:06:00Z'),('Writing','Rewrite this introduction to sound clearer and more direct, while keeping the original meaning.','user','2025-05-20T17:00:00Z'),('Writing','Lead with the concrete result, then explain the method and the one limitation readers should know.','assistant','2025-05-20T17:02:00Z'),('Error codes','I see error code ERR_CERT_DATE_INVALID in Chrome on the staging dashboard.','user','2025-06-01T08:30:00Z'),('Error codes','Check the system clock and renew the TLS certificate, including the intermediate chain.','assistant','2025-06-01T08:35:00Z'),('Machine learning','What is the difference between cosine distance and Euclidean distance for unit vectors?','user','2025-06-10T15:21:00Z'),('Machine learning','For normalized vectors, squared Euclidean distance equals two minus twice the cosine similarity.','assistant','2025-06-10T15:22:00Z'),('Meal prep','Give me quick high protein lunches I can prepare on Sunday for the work week.','user','2025-06-15T12:00:00Z'),('Meal prep','Try chickpea bowls with roasted vegetables, tahini, and a separate container of yogurt sauce.','assistant','2025-06-15T12:05:00Z'),('Design feedback','The settings panel feels crowded on mobile. How can I simplify it?','user','2025-07-03T10:20:00Z'),('Design feedback','Move advanced controls into a disclosure and keep the primary action visible near the top.','assistant','2025-07-03T10:25:00Z'),('Research','Summarize the main tradeoffs between lexical search and dense retrieval for support chat.','user','2025-07-20T16:00:00Z')]

SYNTH.extend([
('Meeting notes','Turn these rough notes into decisions, owners, and next steps.','user','2025-08-01T09:00:00Z'),('Meeting notes','Decision: keep the existing API contract. Priya owns the migration plan by Thursday.','assistant','2025-08-01T09:02:00Z'),('SQL query','How do I find duplicate email addresses in a PostgreSQL table?','user','2025-08-12T14:30:00Z'),('SQL query','Group by lower(email) and filter groups with count greater than one.','assistant','2025-08-12T14:32:00Z'),('Learning plan','Create a two week plan for learning the basics of Rust.','user','2025-08-20T10:00:00Z'),('Learning plan','Focus on ownership, borrowing, enums, and small command line programs each day.','assistant','2025-08-20T10:03:00Z'),('Home network','My Wi-Fi drops when I start a video call. What should I check first?','user','2025-09-01T19:15:00Z'),('Home network','Check whether the router switches channels or whether another device saturates the upload.','assistant','2025-09-01T19:20:00Z'),('Book notes','What were the main themes I noted from the book about attention?','user','2025-09-10T08:00:00Z'),('Book notes','The notes connect deep focus with fewer context switches and deliberate rest.','assistant','2025-09-10T08:04:00Z'),('TypeScript','Explain when a TypeScript discriminated union is useful for API responses.','user','2025-09-18T11:00:00Z'),('TypeScript','A literal tag lets control flow narrow each response shape safely.','assistant','2025-09-18T11:02:00Z')])

SYNTH.extend([('Security review','What should I check before storing access tokens in a browser app?','user','2025-09-25T12:00:00Z'),('Security review','Reduce token lifetime, rotate refresh tokens, and review the browser storage threat model.','assistant','2025-09-25T12:02:00Z')])
def db(store=None):
 return (store or PUBLIC_STORE).connect()
def init(seed_demo=True, store=None):
 store=store or PUBLIC_STORE
 c=db(store); c.executescript('''CREATE TABLE IF NOT EXISTS messages(id TEXT PRIMARY KEY, conversation_id TEXT, parent_id TEXT, role TEXT, text TEXT, ts TEXT, source TEXT); CREATE VIRTUAL TABLE IF NOT EXISTS message_fts USING fts5(id UNINDEXED,text, tokenize="unicode61 remove_diacritics 2"); CREATE TABLE IF NOT EXISTS terms(term TEXT,message_id TEXT,PRIMARY KEY(term,message_id)); CREATE TABLE IF NOT EXISTS vectors(id INTEGER PRIMARY KEY AUTOINCREMENT,message_id TEXT,text TEXT,vector BLOB); CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT);'''); c.commit()
 if seed_demo and c.execute('select count(*) from messages').fetchone()[0]==0:
  rows=[]
  for i,(conv,txt,role,ts) in enumerate(SYNTH): rows.append((f'demo-{i+1:04}',conv,None,role,txt,ts,'Synthetic demo'))
  add_messages(c,rows,store.encoder); c.execute("insert or replace into meta values('dataset','Synthetic demo')"); c.commit()
 c.close()
@lru_cache(maxsize=2)
def sentence_model(model_name):
 from sentence_transformers import SentenceTransformer
 return SentenceTransformer(model_name,local_files_only=True)
def embed(text:str, encoder=None)->np.ndarray:
 encoder=encoder or DEFAULT_ENCODER
 if encoder!='hashing-v1':
  try:
   vector=np.asarray(sentence_model(encoder).encode(text,normalize_embeddings=True),dtype=np.float32)
   if vector.size!=DIM:raise RuntimeError(f'Expected {DIM} dimensions from {encoder}, received {vector.size}')
   return vector
  except Exception as e: raise RuntimeError(f'Encoder "{encoder}" is unavailable locally: {e}') from e
 # Bounded, deterministic feature hashing keeps the synthetic demo instant and keyless.
 v=np.zeros(DIM,dtype=np.float32); words=TOKEN_RE.findall(text.lower())
 feats=words+[' '.join(words[i:i+2]) for i in range(max(0,len(words)-1))]
 for term in feats:
  h=hashlib.blake2b(term.encode('utf-8'),digest_size=8).digest(); n=int.from_bytes(h,'little'); v[n%DIM]+=1 if (n>>8)&1 else -1
 norm=np.linalg.norm(v); return v/norm if norm else v
def add_messages(c, rows, encoder=None):
 for id,conv,parent,role,txt,ts,source in rows:
  if not txt or not txt.strip(): continue
  c.execute('INSERT OR REPLACE INTO messages VALUES(?,?,?,?,?,?,?)',(str(id),str(conv or id),parent,role or 'unknown',txt,ts,source))
  c.execute('DELETE FROM message_fts WHERE id=?',(str(id),)); c.execute('INSERT INTO message_fts(id,text) VALUES(?,?)',(str(id),txt))
  c.execute('DELETE FROM terms WHERE message_id=?',(str(id),)); c.execute('DELETE FROM vectors WHERE message_id=?',(str(id),))
  terms=set(t.lower() for t in TOKEN_RE.findall(txt) if len(t)>1)
  c.executemany('INSERT OR IGNORE INTO terms VALUES(?,?)',[(t,str(id)) for t in terms])
  vec=embed(txt,encoder); c.execute('INSERT INTO vectors(message_id,text,vector) VALUES(?,?,?)',(str(id),txt,vec.tobytes()))
def get_vectors(c):
 rows=c.execute('SELECT id,message_id,vector FROM vectors ORDER BY id').fetchall()
 if not rows:return [],np.empty((0,DIM),np.float32)
 return [dict(id=r['id'],message_id=r['message_id']) for r in rows],np.stack([np.frombuffer(r['vector'],np.float32).copy() for r in rows])
def tree_build(vecs, ids, leaf=32):
 nodes=[]
 def rec(ix):
  n=len(ix); ni=len(nodes); nodes.append(None)
  if n<=leaf: nodes[ni]={'leaf':True,'ix':ix,'count':n}; return ni
  # deterministic farthest pair, then unit difference projection
  a=vecs[ix[0]]; da=np.sum((vecs[ix]-a)**2,axis=1); p=ix[int(np.argmax(da))]
  dbb=np.sum((vecs[ix]-vecs[p])**2,axis=1); q=ix[int(np.argmax(dbb))]
  direction=vecs[q]-vecs[p]; norm=np.linalg.norm(direction)
  if norm<1e-9: nodes[ni]={'leaf':True,'ix':ix,'count':n}; return ni
  direction=direction/norm; proj=vecs[ix]@direction
  order=sorted(range(n),key=lambda j:(float(proj[j]),str(ids[ix[j]])))
  mid=n//2
  if mid==0 or mid==n: nodes[ni]={'leaf':True,'ix':ix,'count':n}; return ni
  left=np.array([ix[j] for j in order[:mid]],dtype=np.int64); right=np.array([ix[j] for j in order[mid:]],dtype=np.int64)
  threshold=float((proj[order[mid-1]]+proj[order[mid]])/2)
  l=rec(left); r=rec(right); nodes[ni]={'leaf':False,'direction':direction,'threshold':threshold,'left':l,'right':r,'count':n}
  return ni
 root=rec(np.arange(len(vecs),dtype=np.int64)) if len(vecs) else None
 return nodes,root
def _pack_tree(nodes, dimension):
 n=len(nodes); directions=np.zeros((n,dimension),np.float32); thresholds=np.zeros(n,np.float32)
 left=np.full(n,-1,np.int64); right=np.full(n,-1,np.int64); counts=np.zeros(n,np.int64)
 starts=np.full(n,-1,np.int64); ends=np.full(n,-1,np.int64); leaf_ids=[]
 for i,node in enumerate(nodes):
  counts[i]=node.get('count',len(node.get('ix',[])))
  if node['leaf']:
   starts[i]=len(leaf_ids); leaf_ids.extend(int(x) for x in node['ix']); ends[i]=len(leaf_ids)
  else:
   directions[i]=node['direction']; thresholds[i]=node['threshold']; left[i]=node['left']; right[i]=node['right']
 return {'directions':directions,'thresholds':thresholds,'left':left,'right':right,'counts':counts,'starts':starts,'ends':ends,'leaf_ids':np.asarray(leaf_ids,np.int64)}
def _unpack_tree(arrays):
 nodes=[]
 for i in range(len(arrays['counts'])):
  if arrays['starts'][i]>=0: nodes.append({'leaf':True,'ix':arrays['leaf_ids'][arrays['starts'][i]:arrays['ends'][i]],'count':int(arrays['counts'][i])})
  else: nodes.append({'leaf':False,'direction':arrays['directions'][i],'threshold':float(arrays['thresholds'][i]),'left':int(arrays['left'][i]),'right':int(arrays['right'][i]),'count':int(arrays['counts'][i])})
 return nodes
def build_index_artifacts(metadata=None, store=None):
 store=store or PUBLIC_STORE
 build_started=time.perf_counter()
 metadata=metadata or {}
 with closing(db(store)) as c:
  count=c.execute('SELECT COUNT(*) FROM vectors').fetchone()[0]
  generation=f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
  index_root=store.directory/'indexes'
  index_root.mkdir(exist_ok=True)
  temp=index_root/f'.building-{generation}'
  temp.mkdir()
  vec_path=temp/'vectors.f32'
  vectors=np.memmap(vec_path,dtype=np.float32,mode='w+',shape=(count,DIM)) if count else np.empty((0,DIM),np.float32)
  ids=[]
  try:
   cursor=c.execute('SELECT id,message_id,vector FROM vectors ORDER BY id')
   offset=0
   while True:
    batch=cursor.fetchmany(2048)
    if not batch: break
    for row in batch:
     vector=np.frombuffer(row['vector'],np.float32)
     if vector.size!=DIM: raise RuntimeError('Vector dimension mismatch')
     vectors[offset]=vector
     ids.append({'vector_id':int(row['id']),'message_id':row['message_id']})
     offset+=1
   if count:vectors.flush()
   nodes,root=tree_build(vectors,ids)
  finally:
   if count:vectors._mmap.close()
  np.save(temp/'vector_ids.npy',np.asarray([x['vector_id'] for x in ids],np.int64),allow_pickle=False)
  (temp/'ids.json').write_text(json.dumps([{'position':i,'message_id':x['message_id']} for i,x in enumerate(ids)],separators=(',',':')),encoding='utf-8')
  np.savez(temp/'tree.npz',root=np.array([-1 if root is None else root],np.int64),**_pack_tree(nodes,DIM))
  source=c.execute("SELECT v FROM meta WHERE k='dataset'").fetchone()
  encoder=c.execute("SELECT v FROM meta WHERE k='encoder'").fetchone()
  actual={**metadata,'dataset':metadata.get('dataset') or (source[0] if source else 'Synthetic demo'),
   'messages':c.execute('SELECT COUNT(*) FROM messages').fetchone()[0], 'vectors':count,
   'encoder':encoder[0] if encoder else store.encoder, 'vector_dimension':DIM,'index_version':generation,
   'index_build_ms':round((time.perf_counter()-build_started)*1000,2)}
 (temp/'manifest.json').write_text(json.dumps(actual,indent=2),encoding='utf-8')
 os.replace(temp,index_root/generation)
 pointer=store.directory/'active_index.json.tmp'
 pointer.write_text(json.dumps({'generation':generation}),encoding='utf-8')
 os.replace(pointer,store.directory/'active_index.json')
 manifest=store.directory/'manifest.json.tmp'
 manifest.write_text(json.dumps(actual,indent=2),encoding='utf-8')
 os.replace(manifest,store.directory/'manifest.json')
 store.close_cache()
 return load_index(store)

def load_index(store=None):
 store=store or PUBLIC_STORE
 try:
  generation=json.loads((store.directory/'active_index.json').read_text())['generation']
 except FileNotFoundError:
  return build_index_artifacts(store=store)
 if store.cache is not None and generation==store.cache['generation']:
  return store.cache
 store.close_cache()
 path=store.directory/'indexes'/generation
 manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
 shape=(manifest['vectors'],manifest['vector_dimension'])
 names=json.loads((path/'ids.json').read_text(encoding='utf-8'))
 vector_ids=np.load(path/'vector_ids.npy',allow_pickle=False).tolist()
 ids=[{'vector_id':int(x),'message_id':y['message_id']} for x,y in zip(vector_ids,names)]
 with np.load(path/'tree.npz',allow_pickle=False) as tree:
  arrays={k:tree[k] for k in tree.files}
  root=int(arrays.pop('root')[0])
 nodes=_unpack_tree(arrays)
 vectors=np.memmap(path/'vectors.f32',dtype=np.float32,mode='r',shape=shape) if shape[0] else np.empty(shape,np.float32)
 store.cache={'generation':generation,'manifest':manifest,'vectors':vectors,'ids':ids,'nodes':nodes,'root':None if root<0 else root}
 store.encoder=manifest['encoder']
 return store.cache
def tree_search(vecs, ids, query, k=10, budget=0, trace_limit=160, nodes=None, root=None):
 if nodes is None:nodes,root=tree_build(vecs,ids)
 trace=[]; leaves=[]; scored=0; pruned=[]; queued=[]; visited=[]; revisited=[]
 if root is None:return [],{'events':[],'leaves_visited':0,'vectors_scored':0,'limited':False}
 # heap by admissible plane lower bound, with near child first. Node inherited bound is a safe bound.
 heap=[(0.0,root,False,None)]; best=[]; limited=False
 while heap:
  bound,ni,is_alt,parent=heapq.heappop(heap); node=nodes[ni]
  if len(best)>=k and bound>best[-1][0]+1e-6:
   pruned.append(ni)
   if len(trace)<trace_limit:trace.append({'type':'pruned','node_id':ni,'count':node['count'],'parent_id':parent,'lower_bound':bound})
   continue
  if is_alt:revisited.append(ni)
  if len(trace)<trace_limit:trace.append({'type':'revisited' if is_alt else 'visited','node_id':ni,'count':node['count'],'parent_id':parent,'queue_size':len(heap)})
  if node['leaf']:
   if budget and len(leaves)>=budget:
    limited=True; queued.append(ni)
    if len(trace)<trace_limit:trace.append({'type':'queued','node_id':ni,'count':node['count'],'reason':'leaf_budget'})
    for queued_item in heap:
     queued.append(queued_item[1])
     if len(trace)<trace_limit:trace.append({'type':'queued','node_id':queued_item[1],'count':nodes[queued_item[1]]['count'],'parent_id':queued_item[3],'reason':'leaf_budget'})
    break
   leaves.append(ni); visited.append(ni); ix=node['ix']; scored+=len(ix)
   ds=np.sum((vecs[ix]-query)**2,axis=1)
   for j,d in zip(ix,ds):
    best.append((float(d),str(ids[j]['message_id']),int(ids[j].get('vector_id',ids[j].get('id',j))))); best.sort(key=lambda x:(x[0],x[1],x[2])); best=best[:k]
   if len(trace)<trace_limit:trace.append({'type':'leaf_visit','node_id':ni,'count':len(ix),'scored':len(ix),'vector_ids':[int(ids[j]['vector_id'] if 'vector_id' in ids[j] else ids[j]['id']) for j in ix[:12]]})
   continue
  proj=float(query@node['direction']); t=node['threshold']; near=node['left'] if proj<=t else node['right']; alt=node['right'] if near==node['left'] else node['left']
  alt_bound=max(bound,abs(proj-t))
  near_count=nodes[near]['count'];alt_count=nodes[alt]['count']; selected='left' if near==node['left'] else 'right'
  if near_count+alt_count!=node['count']:raise AssertionError(f'child counts do not sum at node {ni}')
  if len(trace)<trace_limit: trace.append({'type':'split','node_id':ni,'threshold':t,'query_projection':proj,'selected_branch':selected,'parent_count':node['count'],'children':[{'branch':'left','id':node['left'],'count':nodes[node['left']]['count'],'state':'chosen' if near==node['left'] else 'queued'},{'branch':'right','id':node['right'],'count':nodes[node['right']]['count'],'state':'chosen' if near==node['right'] else 'queued'}],'queue_size':len(heap)+1,'alternate_bound':alt_bound})
  heapq.heappush(heap,(bound,near,False,ni)); heapq.heappush(heap,(alt_bound,alt,True,ni)); queued.append(alt)
 return best,{'events':trace,'leaves_visited':len(leaves),'vectors_scored':scored,'pruned':pruned[:trace_limit],'queued':queued[:trace_limit],'visited':visited[:trace_limit],'revisited':revisited[:trace_limit],'limited':limited,'trace_truncated':len(trace)>=trace_limit}
def rows_by_ids(c, ids):
 if not ids:return []
 marks=','.join('?' for _ in ids); rows=c.execute(f'SELECT id,conversation_id,role,text,ts,source FROM messages WHERE id IN ({marks})',ids).fetchall(); d={r['id']:dict(r) for r in rows}; return [d[i] for i in ids if i in d]
class SearchReq(BaseModel): query:str; mode:str='Hybrid'; k:int=10; leaf_budget:int=0; google_assist:bool=False
from backend.sessions import COOKIE, TOKEN, SessionManager, new_token
from contextvars import ContextVar
import logging
from starlette.responses import JSONResponse

private_request=ContextVar('private_request',default=False)
class PublicAccessLog(logging.Filter):
 def filter(self, record):
  return not private_request.get()

app=FastAPI(title='RecallTree local API')
app.add_middleware(CORSMiddleware,allow_origins=['http://127.0.0.1:5173','http://localhost:5173'],allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
app.state.public_store=PUBLIC_STORE
app.state.sessions=None

@app.middleware('http')
async def privacy_boundary(request, call_next):
 private=bool(request.cookies.get(COOKIE)) or request.url.path.startswith('/api/import')
 context=private_request.set(private)
 try:
  response=await call_next(request)
 except Exception:
  if not private:logging.getLogger('recalltree').exception('Public request failed')
  else:logging.getLogger('recalltree').warning('Private request failed; request contents omitted.')
  response=JSONResponse({'detail':'The server could not complete this request.'},status_code=500)
 finally:
  private_request.reset(context)
 if request.url.path.startswith('/api/'):
  response.headers['Cache-Control']='no-store'
 return response

class PrivateLoggingContext:
 def __init__(self, app):self.app=app
 async def __call__(self, scope, receive, send):
  from starlette.requests import Request as RawRequest
  if scope['type']!='http':
   return await self.app(scope,receive,send)
  request=RawRequest(scope)
  flag=private_request.set(bool(request.cookies.get(COOKIE)) or scope['path'].startswith('/api/import'))
  try:await self.app(scope,receive,send)
  finally:private_request.reset(flag)

app.add_middleware(PrivateLoggingContext)

def session_manager(request):
 return request.app.state.sessions

def cookie(response, request, value):
 response.set_cookie(COOKIE,value,httponly=True,samesite='strict',secure=request.url.scheme=='https',path='/')

def request_store(request:Request, response:Response):
 manager=session_manager(request)
 token=request.cookies.get(COOKIE)
 if not token or not TOKEN.fullmatch(token):
  token=new_token()
  cookie(response,request,token)
 return leased_index(request,token)

@contextmanager
def leased_index(request, token):
 manager=session_manager(request)
 with manager.lease(token,request.app.state.public_store,touch=request.url.path!='/api/status') as (store,state):
  request.state.session_state=state
  request.state.session_token=token
  yield store

@app.on_event('startup')
def startup():
 store=app.state.public_store
 init(seed_demo=not (store.directory/'manifest.json').exists() and store.directory.name.lower()=='data',store=store)
 load_index(store)
 if app.state.sessions is None:app.state.sessions=SessionManager()
 app.state.sessions.start()
 access=logging.getLogger('uvicorn.access')
 if not any(isinstance(f,PublicAccessLog) for f in access.filters):access.addFilter(PublicAccessLog())

@app.on_event('shutdown')
def shutdown():
 app.state.sessions.close()
 app.state.public_store.close()

@app.get('/api/status')
def status(request:Request, response:Response, store=Depends(request_store)):
 with store as store:
  if request.state.session_state['session_state']=='expired':cookie(response,request,new_token())
  index=load_index(store)
  m=index['manifest']
  configured=os.getenv('RECALLTREE_EMBEDDING_MODEL')
  warning=None
  if configured and configured!=m['encoder']:
   try:embed('encoder availability check',configured);warning='Configured encoder differs from the active index encoder.'
   except RuntimeError:warning='Configured encoder is unavailable locally. Prior completed index remains active.'
  return {'dataset':m['dataset'],'source_revision':m.get('revision','local'),'messages':m['messages'],'vectors':m['vectors'],
   'status':'ready','encoder':m['encoder'],'configured_encoder':configured or 'hashing-v1','encoder_warning':warning,
   'index_version':m['index_version'],'tree_loaded':True,'google_configured':bool(os.getenv('GEMINI_API_KEY')),
   'session_timeout_seconds':session_manager(request).timeout,**request.state.session_state}
def google_decision(query):
 key=os.getenv('GEMINI_API_KEY'); model=os.getenv('GEMINI_MODEL','gemini-2.0-flash'); start=time.perf_counter()
 if not key:return {'fallback':True,'reason':'GEMINI_API_KEY is not configured','latency_ms':0}
 try:
  from google import genai
  from google.genai import types
  client=genai.Client(api_key=key,http_options={'timeout':2500})
  schema={'type':'OBJECT','properties':{'mode':{'type':'STRING','enum':MODES},'query':{'type':'STRING'}},'required':['mode','query']}
  res=client.models.generate_content(model=model,contents=json.dumps({'query':query,'allowed_modes':MODES}),config=types.GenerateContentConfig(response_mime_type='application/json',response_schema=schema,temperature=0))
  obj=json.loads(res.text); rewritten=obj['query']
  # restore quoted literals and code-like tokens to prevent losing exact identifiers
  protected=re.findall(r'"[^"\n]+"|\b[A-Z][A-Z0-9_-]{2,}\b|\b\d{3,}\b|\b[\w.-]+\.[A-Za-z]{1,8}\b|\b[a-zA-Z]+[-_][a-zA-Z0-9_-]+\b',query)
  if any(x not in rewritten for x in protected): rewritten=query
  if obj['mode'] not in MODES or not rewritten.strip(): raise ValueError('invalid response')
  return {'fallback':False,'mode':obj['mode'],'query':rewritten,'latency_ms':round((time.perf_counter()-start)*1000,2)}
 except Exception as e:return {'fallback':True,'reason':type(e).__name__,'latency_ms':round((time.perf_counter()-start)*1000,2)}
@app.post('/api/search')
def search(req:SearchReq, request:Request, store=Depends(request_store)):
 with store as store:
  if session_manager(request).was_private(request.state.session_token) and (req.google_assist or req.mode=='Auto'):
   raise HTTPException(403,'Google assist is disabled for temporary uploads.')
  if req.mode not in MODES+['Auto']: raise HTTPException(400,'Unknown search mode')
  if req.mode=='Auto' and not req.google_assist: raise HTTPException(400,'Auto mode requires Google assist')
  original=req.query.strip(); effective=original; mode='Hybrid' if req.mode=='Auto' else req.mode; decision=None
  if req.google_assist:
   decision=google_decision(original)
   if not decision['fallback']:
    effective=decision['query']
    if req.mode=='Auto': mode=decision['mode']
  index=load_index(store)
  with closing(db(store)) as c:
   start=time.perf_counter(); k=max(1,min(req.k,50)); ranked={}; traces={}
   terms=sorted(set(t.lower() for t in TOKEN_RE.findall(effective) if len(t)>1))
   if mode in ['Exact Keywords','Hybrid'] and terms:
    sets=[]; exact_trace=[]
    for term in terms:
     total=c.execute('SELECT COUNT(DISTINCT term) FROM terms').fetchone()[0]; lo=0; hi=total-1; found=False; steps=[]
     while lo<=hi:
      mid=(lo+hi)//2; pivot=c.execute('SELECT term FROM terms GROUP BY term ORDER BY term LIMIT 1 OFFSET ?',(mid,)).fetchone()
      if pivot is None: break
      value=pivot[0]; steps.append({'low':lo,'mid':mid,'high':hi,'pivot':value})
      if value==term: found=True; break
      if value<term: lo=mid+1
      else: hi=mid-1
     rr=[r[0] for r in c.execute('SELECT message_id FROM terms WHERE term=? ORDER BY message_id',(term,)).fetchall()] if found else []
     sets.append(set(rr)); exact_trace.append({'term':term,'matches':len(rr),'steps':steps[:32]})
    common=set.intersection(*sets) if sets else set(); ranked['Exact Keywords']=[(x,1.0) for x in sorted(common)]; traces['exact']={'terms':exact_trace,'matches':len(common)}
   if mode in ['Ranked Keywords','Hybrid'] and terms:
    query=' OR '.join('"'+t.replace('"','')+'"' for t in terms)
    try: ranked['Ranked Keywords']=[(r['id'],float(-r['rank'])) for r in c.execute('SELECT id,bm25(message_fts) AS rank FROM message_fts WHERE message_fts MATCH ? ORDER BY rank LIMIT ?',(query,k*5)).fetchall()]
    except sqlite3.Error: ranked['Ranked Keywords']=[]
   if mode in ['Semantic Tree','Exact Semantic','Hybrid']:
    ids,vecs=index['ids'],index['vectors']; q=embed(effective,index['manifest']['encoder'])
    if mode in ['Semantic Tree','Hybrid']:
     result,tr=tree_search(vecs,ids,q,k,req.leaf_budget,nodes=index['nodes'],root=index['root']); ranked['Semantic Tree']=[(x[1],1/(1+math.sqrt(x[0]))) for x in result]; traces['tree']=tr
    else:
     best=[]
     for start_i in range(0,len(vecs),8192):
      end_i=min(len(vecs),start_i+8192); block=np.asarray(vecs[start_i:end_i]); d=np.sum((block-q)**2,axis=1)
      best.extend((float(d[j]),ids[start_i+j]['message_id'],ids[start_i+j]['vector_id']) for j in range(len(d))); best.sort(key=lambda x:(x[0],x[1],x[2])); best=best[:k]
     ranked['Exact Semantic']=[(mid,1/(1+math.sqrt(d))) for d,mid,_ in best]
   if mode=='Hybrid':
    score={}
    for name in ['Ranked Keywords','Semantic Tree','Exact Keywords']:
     for rank,(mid,_) in enumerate(ranked.get(name,[]),1):score[mid]=score.get(mid,0)+1/(60+rank)
    final=sorted(score,key=lambda x:(-score[x],x))[:k]
   else: final=[x for x,_ in ranked.get(mode,[])[:k]]
   results=rows_by_ids(c,final); elapsed=(time.perf_counter()-start)*1000
   return {'query':original,'effective_query':effective,'mode':mode,'selected_mode':req.mode,'results':results,'result_count':len(results),'latency_ms':round(elapsed,2),'trace':traces,'limited':bool(traces.get('tree',{}).get('limited')),'decision':decision,'comparisons':{key:[{'id':i,'score':s} for i,s in val[:k]] for key,val in ranked.items()}}
@app.get('/api/conversations/{conversation_id}')
def conversation(conversation_id:str, highlight:str|None=None, store=Depends(request_store)):
 with store as store:
  with closing(db(store)) as c:
   rows=c.execute('SELECT id,conversation_id,parent_id,role,text,ts,source FROM messages WHERE conversation_id=?',(conversation_id,)).fetchall()
  if not rows:raise HTTPException(404,'Conversation not found')
  messages=[dict(r) for r in rows]; by_id={m['id']:m for m in messages}; present=set(by_id)
  def depth(mid,visiting=None):
   visiting=visiting or set()
   if mid in visiting:return 0
   parent=by_id[mid].get('parent_id')
   if parent not in by_id:return 0
   return 1+depth(parent,visiting|{mid})
  for item in messages:item['order_depth']=depth(item['id'])
  messages.sort(key=lambda item:(item.get('ts') or '',item['order_depth'],item['id']))
  return {'id':conversation_id,'messages':messages,'highlight_message_id':highlight if highlight in present else None,'message_count':len(messages)}
@app.post('/api/import/chatgpt')
def import_chatgpt(request:Request, response:Response, file:UploadFile=File(...)):
 from backend.ingest import parse_chatgpt
 try:
  rows=parse_chatgpt(json.loads(file.file.read().decode('utf-8-sig')))
 except (ValueError,TypeError,KeyError,AttributeError,UnicodeError):
  raise HTTPException(400,'Choose a valid ChatGPT conversations.json export.') from None
 finally:
  file.file.close()
 if not rows:raise HTTPException(400,'No text messages were found in this export.')
 manager=session_manager(request)
 token=request.cookies.get(COOKIE)
 if not token or not TOKEN.fullmatch(token):token=new_token()
 # Install the cookie on errors too, so pending cleanup can be retried.
 try:
  public=request.app.state.public_store
  with public.lock:encoder=load_index(public)['manifest']['encoder']
  count=manager.replace(token,rows,encoder)
 except HTTPException:raise
 except Exception:
  logging.getLogger('recalltree').warning('Temporary upload build failed; private contents omitted.')
  result=JSONResponse({'detail':'Upload build failed. The last completed index remains usable.'},status_code=500)
  cookie(result,request,token)
  return result
 cookie(response,request,token)
 return {'imported':count,'messages':count,'dataset':'Temporary upload','private_session':True}

@app.post('/api/session/end')
def end_session(request:Request, response:Response):
 manager=session_manager(request)
 deleted=manager.end(request.cookies.get(COOKIE))
 if not deleted:
  response.status_code=202
  return {'deleted':False,'cleanup_pending':True,'detail':'Files are still being deleted. Cleanup will retry; you can retry End session.'}
 response.delete_cookie(COOKIE,path='/',httponly=True,samesite='strict',secure=request.url.scheme=='https')
 return {'deleted':True,'cleanup_pending':False}

@app.get('/api/reports')
def reports():
 p=ROOT/'reports'; items=[json.loads(f.read_text()) for f in p.glob('*.json') if f.is_file()] if p.exists() else []
 for r in items:r['kind']='real' if r.get('dataset') not in ('Synthetic demo','Synthetic','unknown') else 'synthetic'
 return sorted(items,key=lambda x:x.get('created_at',x.get('timestamp','')),reverse=True)
