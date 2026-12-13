"""Import a local ChatGPT export or a bounded Hugging Face dataset stream."""
import argparse, json, os, random
from pathlib import Path

def args_parser():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['chatgpt','oasst1','wildchat'],required=True);p.add_argument('--path');p.add_argument('--revision',default='main');p.add_argument('--split',default='train');p.add_argument('--language',default='en');p.add_argument('--max-messages',type=int,default=0);p.add_argument('--batch-size',type=int,default=256);p.add_argument('--seed',type=int,default=42);p.add_argument('--index-dir',default='data');return p
def chat_rows(path):
 return parse_chatgpt(json.loads(Path(path).read_text(encoding='utf-8-sig')))

def parse_chatgpt(data):
 if not isinstance(data,(list,dict)):raise ValueError('Invalid export')
 conversations=data if isinstance(data,list) else data.get('conversations')
 if not isinstance(conversations,list):raise ValueError('Expected conversations')
 rows=[]
 for conv in conversations:
  if not isinstance(conv,dict):raise ValueError('Invalid conversation')
  cid=str(conv.get('id') or conv.get('conversation_id') or 'conversation'); mapping=conv.get('mapping') or {}
  if not isinstance(mapping,dict):raise ValueError('Invalid mapping')
  message_ids={str(key):str(((value or {}).get('message') or {}).get('id') or key) for key,value in mapping.items()}
  for mid,node in mapping.items():
   msg=(node or {}).get('message') or {};content=msg.get('content') or {};parts=content.get('parts',[]) if isinstance(content,dict) else [];text='\n'.join(str(x) for x in parts if isinstance(x,(str,int,float)))
   if text.strip():rows.append((msg.get('id') or mid,cid,message_ids.get(str((node or {}).get('parent')), (node or {}).get('parent')),(msg.get('author') or {}).get('role','unknown'),text,str(msg.get('create_time') or ''),'ChatGPT export'))
 return rows
def hf_stream(a):
 from datasets import load_dataset
 name='OpenAssistant/oasst1' if a.dataset=='oasst1' else 'allenai/WildChat-1M'
 ds=load_dataset(name,split=a.split,revision=a.revision,streaming=True)
 for i,r in enumerate(ds):
  if a.dataset=='oasst1':
   if a.language and r.get('lang')!=a.language:continue
   text=r.get('text',''); mid=r.get('message_id') or r.get('message_tree_id') or str(i);cid=r.get('message_tree_id') or mid;parent=r.get('parent_id');role=r.get('role','unknown');ts=r.get('created_date','')
  else:
   conv=r.get('conversation') or r.get('messages') or [];cid=str(r.get('conversation_id') or r.get('id') or i)
   if isinstance(conv,str):
    try:conv=json.loads(conv)
    except Exception:conv=[]
   for j,m in enumerate(conv if isinstance(conv,list) else []):
    text=m.get('content') or m.get('text') or '';mid=m.get('message_id') or f'{cid}-{j}';role=m.get('role','unknown');parent=m.get('parent_id');ts=m.get('timestamp') or r.get('timestamp','')
    if text:yield (mid,cid,parent,role,str(text),str(ts),'WildChat-1M')
   continue
  if text:yield (mid,cid,parent,role,str(text),str(ts),'OpenAssistant/oasst1')
def main():
 a=args_parser().parse_args(); out=Path(a.index_dir).resolve();out.mkdir(parents=True,exist_ok=True);os.environ['RECALLTREE_DATA_DIR']=str(out)
 from backend import main as m
 store=m.IndexStore(out,m.DEFAULT_ENCODER)
 m.init(seed_demo=False,store=store); m.embed('encoder preflight',store.encoder)
 if a.dataset!='chatgpt':
  # Never carry the built-in demo rows into a public-corpus index.
  c=m.db(store); demo_ids=[r[0] for r in c.execute("SELECT id FROM messages WHERE source='Synthetic demo'")]
  for mid in demo_ids:
   c.execute('DELETE FROM message_fts WHERE id=?',(mid,)); c.execute('DELETE FROM terms WHERE message_id=?',(mid,)); c.execute('DELETE FROM vectors WHERE message_id=?',(mid,)); c.execute('DELETE FROM messages WHERE id=?',(mid,))
  c.commit();c.close()
 if a.dataset=='chatgpt':
  if not a.path:raise SystemExit('--path is required for ChatGPT exports')
  stream=iter(chat_rows(a.path))
 else:stream=hf_stream(a)
 c=m.db(store);batch=[];seen=0;inserted=0
 for row in stream:
  if a.max_messages and seen>=a.max_messages:break
  seen+=1;batch.append(row)
  if len(batch)>=a.batch_size:m.add_messages(c,batch,store.encoder);inserted+=len(batch);batch=[];c.commit()
 if batch:m.add_messages(c,batch,store.encoder);inserted+=len(batch);c.commit()
 dataset={'chatgpt':'ChatGPT export','oasst1':'OpenAssistant/oasst1','wildchat':'allenai/WildChat-1M'}[a.dataset]
 c.execute("insert or replace into meta values('dataset',?)",(dataset,));c.execute("insert or replace into meta values('encoder',?)",(store.encoder,));c.commit();c.close()
 manifest={'dataset':dataset,'revision':a.revision,'split':a.split,'language':a.language if a.dataset=='oasst1' else None,'max_messages':a.max_messages,'batch_size':a.batch_size,'seed':a.seed,'imported_messages':inserted,'encoder':store.encoder,'vector_dimension':m.DIM}
 index=m.build_index_artifacts(manifest,store);print(json.dumps(index['manifest'],indent=2));store.close()
if __name__=='__main__':main()
