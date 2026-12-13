import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend import main as m
from backend.sessions import COOKIE, SessionManager, new_token


def export():
    return [{'id':f'private-conversation-{i}', 'mapping':{
        str(j): {'parent':str(j-1) if j else None, 'message':{
            'id':f'private-message-{i}-{j}', 'author':{'role':'user'},
            'content':{'parts':[f'privateuniquemarker note {i} reply {j}']}
        }} for j in range(4)
    }} for i in range(12)]


class TemporarySessions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = m.IndexStore(Path(self.tmp.name)/'public')
        m.init(store=self.store)
        m.build_index_artifacts(store=self.store)
        self.manager = SessionManager(Path(self.tmp.name)/'sessions', timeout=60, interval=.03)
        self.old_store, self.old_manager = m.app.state.public_store, m.app.state.sessions
        m.app.state.public_store, m.app.state.sessions = self.store, self.manager
        self.before = self.store.database.read_bytes()
        self.reports = {p.name:p.read_bytes() for p in (m.ROOT/'reports').glob('*') if p.is_file()}

    def tearDown(self):
        self.manager.close()
        self.store.close()
        m.app.state.public_store, m.app.state.sessions = self.old_store, self.old_manager
        self.tmp.cleanup()

    def upload(self, client, payload=None):
        return client.post('/api/import/chatgpt', files={'file':('fictional.json',json.dumps(export() if payload is None else payload),'application/json')})

    def search(self, client, **kwargs):
        return client.post('/api/search',json={'query':'privateuniquemarker','mode':'Exact Keywords',**kwargs})

    def test_isolation_cookie_google_and_public_reports(self):
        with TestClient(m.app) as first:
            second=TestClient(m.app)
            try:
                before=first.get('/api/status').json()
                self.assertEqual(self.upload(first).status_code,200)
                active=first.get('/api/status').json()
                self.assertEqual((active['dataset'],active['messages']),('Temporary upload',48))
                self.assertEqual(second.get('/api/status').json()['messages'],34)
                self.assertEqual(self.search(second).json()['result_count'],0)
                self.assertEqual(second.get('/api/conversations/private-conversation-0').status_code,404)
                self.assertEqual(self.search(first).status_code,200)
                with patch('backend.main.google_decision') as google:
                    self.assertEqual(self.search(first,google_assist=True).status_code,403)
                    self.assertEqual(self.search(first,mode='Auto').status_code,403)
                    google.assert_not_called()
                header=first.get('/api/status').headers.get('set-cookie','')
                token=first.cookies.get(COOKIE)
                self.assertEqual(len(token),43)
                self.assertTrue(self.manager.path(token).exists())
                private_files=list(self.manager.path(token).rglob('*'))
                self.assertFalse(any(p.name=='fictional.json' for p in private_files))
                self.assertEqual(before['messages'],second.get('/api/status').json()['messages'])
                self.assertEqual(self.reports,{p.name:p.read_bytes() for p in (m.ROOT/'reports').glob('*') if p.is_file()})
                self.assertEqual(self.before,self.store.database.read_bytes())
            finally:
                second.close()

    def test_cookie_http_and_https(self):
        with TestClient(m.app) as http:
            cookie=http.get('/api/status').headers['set-cookie']
            self.assertIn('HttpOnly',cookie)
            self.assertIn('SameSite=strict',cookie)
            self.assertNotIn('Secure',cookie)
        with TestClient(m.app,base_url='https://localhost') as https:
            self.assertIn('Secure',https.get('/api/status').headers['set-cookie'])

    def test_invalid_and_failed_replacement_preserves_previous(self):
        with TestClient(m.app) as client:
            self.upload(client)
            token=client.cookies.get(COOKIE)
            directory=self.manager.path(token)
            previous=self.manager.read(directory)['index']
            for bad in [None,{},[],{'conversations':'bad'},[{'mapping':[]}]]:
                response=client.post('/api/import/chatgpt',files={'file':('bad.json',json.dumps(bad),'application/json')})
                self.assertEqual(response.status_code,400)
            self.assertEqual(client.post('/api/import/chatgpt',files={'file':('bad.json','invalid','application/json')}).status_code,400)
            with patch('backend.main.build_index_artifacts',side_effect=RuntimeError('privateuniquemarker')):
                response=self.upload(client)
                self.assertEqual(response.status_code,500)
                self.assertNotIn('privateuniquemarker',response.text)
            self.assertEqual(self.manager.read(directory)['index'],previous)
            self.assertFalse(list(directory.glob('build-*')))
            self.assertEqual(client.get('/api/status').json()['messages'],48)
            self.assertGreater(self.search(client).json()['result_count'],0)
            self.assertEqual(self.upload(client).status_code,200)
            self.assertEqual(len(list(directory.glob('index-*'))),1)

    def test_end_closes_windows_resources_and_revokes_stale_cookie(self):
        with TestClient(m.app) as client:
            self.upload(client)
            client.get('/api/status')
            token=client.cookies.get(COOKIE)
            store=next(iter(self.manager.stores.values()))
            connection=store.connect()
            connection.execute('SELECT * FROM messages').fetchone()
            vectors=store.cache['vectors']
            response=client.post('/api/session/end')
            self.assertTrue(response.json()['deleted'])
            self.assertFalse(self.manager.path(token).exists())
            self.assertTrue(vectors._mmap.closed)
            with self.assertRaises(sqlite3.ProgrammingError):connection.execute('SELECT 1')
            self.assertIsNone(client.cookies.get(COOKIE))
            self.assertEqual(client.get('/api/status').json()['messages'],34)
            self.assertEqual(self.search(client).json()['result_count'],0)
            with patch('backend.main.google_decision') as google:
                denied=client.post('/api/search',headers={'Cookie':COOKIE+'='+token},json={'query':'privateuniquemarker','mode':'Hybrid','google_assist':True})
                self.assertEqual(denied.status_code,403)
                google.assert_not_called()

    def test_failed_deletion_is_truthful_and_periodic_cleanup_retries(self):
        with TestClient(m.app) as client:
            self.upload(client)
            token=client.cookies.get(COOKIE)
            with patch('backend.sessions.shutil.rmtree',side_effect=PermissionError('locked')):
                response=client.post('/api/session/end')
                self.assertEqual(response.status_code,202)
                self.assertFalse(response.json()['deleted'])
                self.assertEqual(client.cookies.get(COOKIE),token)
                self.assertTrue(client.get('/api/status').json()['cleanup_pending'])
                self.assertTrue(self.manager.path(token).exists())
            deadline=time.monotonic()+3
            while self.manager.path(token).exists() and time.monotonic()<deadline:time.sleep(.03)
            self.assertFalse(self.manager.path(token).exists())
            self.assertTrue(client.post('/api/session/end').json()['deleted'])

    def test_short_expiry_and_startup_sweep(self):
        self.manager.timeout=.12
        with TestClient(m.app) as client:
            self.upload(client)
            token=client.cookies.get(COOKIE)
            deadline=time.monotonic()+3
            while self.manager.path(token).exists() and time.monotonic()<deadline:time.sleep(.03)
            self.assertFalse(self.manager.path(token).exists())
            self.assertEqual(client.get('/api/status').json()['messages'],34)
        stale=self.manager.path(new_token())
        stale.mkdir()
        (stale/'private.sqlite').write_bytes(b'fictional private data')
        self.manager.save(stale,{'last_used':0})
        restarted=SessionManager(self.manager.root,timeout=.12,interval=.03)
        restarted.start()
        try:self.assertFalse(stale.exists())
        finally:restarted.close()

    def test_end_waits_for_in_flight_search(self):
        with TestClient(m.app) as client:
            self.upload(client)
            entered=threading.Event()
            release=threading.Event()
            original=m.rows_by_ids
            def slow_fetch(*args):
                entered.set()
                self.assertTrue(release.wait(5))
                return original(*args)
            with ThreadPoolExecutor(max_workers=2) as executor, patch('backend.main.rows_by_ids',side_effect=slow_fetch):
                searching=executor.submit(self.search,client)
                self.assertTrue(entered.wait(3))
                ending=executor.submit(client.post,'/api/session/end')
                time.sleep(.08)
                self.assertFalse(ending.done())
                release.set()
                self.assertEqual(searching.result(timeout=5).status_code,200)
                self.assertTrue(ending.result(timeout=5).json()['deleted'])


if __name__=='__main__':
    unittest.main()
