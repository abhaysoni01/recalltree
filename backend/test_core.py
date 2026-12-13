import tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from backend import main as m

class SearchCoreTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory()
  self.store=m.IndexStore(Path(self.tmp.name)/'public')
  self.default_patch=patch.object(m,'PUBLIC_STORE',self.store);self.default_patch.start()
  self.previous_store=m.app.state.public_store;self.previous_sessions=m.app.state.sessions
  m.app.state.public_store=self.store
  from backend.sessions import SessionManager
  m.app.state.sessions=SessionManager(Path(self.tmp.name)/'sessions')
  m.init()
  c=m.db();c.execute('DELETE FROM messages');c.execute('DELETE FROM message_fts');c.execute('DELETE FROM terms');c.execute('DELETE FROM vectors');rows=[]
  texts=['same text vector duplicate','same text vector duplicate']+[f'boundary candidate topic group number {i}' for i in range(38)]
  from datetime import datetime
  from backend.main import embed
  for i,text in enumerate(texts):rows.append((f'id-{i:03}',f'c-{i}',f'p-{i-1}' if i else None,'user',text,'2026-01-01','test'))
  m.add_messages(c,rows);c.commit();c.close()
 def tearDown(self):
  m.app.state.sessions.close();self.store.close()
  m.app.state.public_store=self.previous_store;m.app.state.sessions=self.previous_sessions
  self.default_patch.stop();self.tmp.cleanup()
 def test_unbudgeted_tree_matches_exact_on_duplicates_and_ties(self):
  c=m.db();ids,v=m.get_vectors(c);c.close();q=m.embed('boundary topic group candidate')
  d=np.sum((v-q)**2,axis=1);exact=sorted(range(len(d)),key=lambda i:(float(d[i]),ids[i]['message_id'],ids[i]['id']))[:10]
  got,_=m.tree_search(v,ids,q,10,0);self.assertEqual([ids[i]['message_id'] for i in exact],[x[1] for x in got])
 def test_search_modes_and_trace(self):
  with TestClient(m.app) as client:
   self.assertEqual(client.get('/api/status').json()['messages'],40)
   exact=client.post('/api/search',json={'query':'duplicate','mode':'Exact Keywords'}).json();self.assertEqual(len(exact['results']),2);self.assertTrue(exact['trace']['exact']['terms'][0]['steps'])
   ranked=client.post('/api/search',json={'query':'boundary topic','mode':'Ranked Keywords'}).json();self.assertGreater(len(ranked['results']),0)
   tree=client.post('/api/search',json={'query':'boundary topic','mode':'Semantic Tree','leaf_budget':0}).json();self.assertGreater(len(tree['trace']['tree']['events']),0)
   splits=[e for e in tree['trace']['tree']['events'] if e['type']=='split'];self.assertTrue(splits);self.assertTrue(all(sum(c['count'] for c in e['children'])==e['parent_count'] for e in splits))
   semantic=client.post('/api/search',json={'query':'boundary topic','mode':'Exact Semantic'}).json();self.assertEqual(len(semantic['results']),10)
   hybrid=client.post('/api/search',json={'query':'boundary topic','mode':'Hybrid'}).json();self.assertEqual(hybrid['mode'],'Hybrid')
 def test_assist_falls_back_without_key(self):
  with TestClient(m.app) as client:
   res=client.post('/api/search',json={'query':'ERR_42','mode':'Exact Keywords','google_assist':True}).json();self.assertTrue(res['decision']['fallback']);self.assertEqual(res['effective_query'],'ERR_42')
 def test_assisted_decision_mock_and_explicit_mode_precedence(self):
  suggestion={'fallback':False,'mode':'Ranked Keywords','query':'retrieval','latency_ms':4}
  with TestClient(m.app) as client,patch('backend.main.google_decision',return_value=suggestion):
   auto=client.post('/api/search',json={'query':'retrieval','mode':'Auto','google_assist':True}).json();self.assertEqual(auto['mode'],'Ranked Keywords')
   explicit=client.post('/api/search',json={'query':'retrieval','mode':'Exact Keywords','google_assist':True}).json();self.assertEqual(explicit['mode'],'Exact Keywords');self.assertEqual(explicit['effective_query'],'retrieval')
 def test_chatgpt_json_import(self):
  payload={'id':'conv-json','mapping':{'root':{'parent':None,'message':{'id':'root-json','author':{'role':'user'},'content':{'parts':['parent text']},'create_time':1730000000}},'child':{'parent':'root-json','message':{'id':'msg-json','author':{'role':'assistant'},'content':{'parts':['imported needle text']},'create_time':1730000001}}}}
  with TestClient(m.app) as client:
   response=client.post('/api/import/chatgpt',files={'file':('export.json',__import__('json').dumps([payload]),'application/json')});self.assertEqual(response.status_code,200)
   result=client.post('/api/search',json={'query':'needle','mode':'Exact Keywords'}).json();self.assertEqual(result['results'][0]['id'],'msg-json')
   conv=client.get('/api/conversations/conv-json?highlight=msg-json').json();self.assertEqual(conv['highlight_message_id'],'msg-json');self.assertEqual(conv['messages'][0]['order_depth'],0);self.assertEqual(conv['messages'][1]['parent_id'],'root-json');self.assertEqual(conv['messages'][1]['order_depth'],1)
 def test_index_reopens_from_memmap_and_keeps_manifest(self):
  with TestClient(m.app) as client:
   status=client.get('/api/status').json();first=m.load_index();self.assertIsInstance(first['vectors'],np.memmap)
   vector=first['vectors'][0].copy();self.store.close_cache();reopened=m.load_index();self.assertIsInstance(reopened['vectors'],np.memmap);np.testing.assert_array_equal(vector,reopened['vectors'][0]);self.assertEqual(status['encoder'],'hashing-v1')
 def test_missing_configured_encoder_warns_and_keeps_active_index(self):
  with TestClient(m.app) as client:
   before=client.get('/api/status').json()['index_version']
   with patch.dict(os.environ,{'RECALLTREE_EMBEDDING_MODEL':'missing/local-model'}):
    status=client.get('/api/status').json();self.assertIn('unavailable locally',status['encoder_warning']);self.assertIn('Prior completed index remains active',status['encoder_warning'])
    result=client.post('/api/search',json={'query':'boundary topic','mode':'Exact Semantic'}).json();self.assertEqual(result['mode'],'Exact Semantic')
   self.assertEqual(client.get('/api/status').json()['index_version'],before)

if __name__=='__main__':unittest.main()
