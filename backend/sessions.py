"""Temporary upload leases, atomic replacements, and retryable deletion."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import uuid
from filelock import FileLock, Timeout
from fastapi import HTTPException
from backend.storage import IndexStore

COOKIE = 'recalltree_session'
TOKEN = re.compile(r'^[A-Za-z0-9_-]{43}$')
DIRECTORY = re.compile(r'^[a-f0-9]{64}$')
logger = logging.getLogger('recalltree.sessions')


class SessionManager:
    def __init__(self, root=None, timeout=None, interval=None):
        app_id = hashlib.sha256(str(Path(__file__).resolve().parents[1]).encode()).hexdigest()[:12]
        self.root = Path(root or Path(tempfile.gettempdir()) / ('recalltree-sessions-' + app_id)).resolve()
        self.timeout = float(timeout if timeout is not None else os.getenv('RECALLTREE_SESSION_TIMEOUT_SECONDS', '1800'))
        self.interval = float(interval if interval is not None else os.getenv('RECALLTREE_CLEANUP_INTERVAL_SECONDS', '30'))
        if self.timeout <= 0 or self.interval <= 0:
            raise ValueError('Session timeout and cleanup interval must be positive')
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        (self.root / 'locks').mkdir(mode=0o700, exist_ok=True)
        self.stores = {}
        self.stop_event = threading.Event()
        self.thread = None

    def path(self, token):
        if not token or not TOKEN.fullmatch(token):
            return None
        return self.root / hashlib.sha256(token.encode()).hexdigest()

    def read(self, path):
        try:
            return json.loads((path / 'session.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None

    def was_private(self, token):
        path = self.path(token)
        return path is not None and (self.root / 'locks' / (path.name + '.private')).exists()

    def revoke(self, path):
        (self.root / 'locks' / (path.name + '.ended')).touch()

    def save(self, path, metadata):
        temporary = path / 'session.json.tmp'
        temporary.write_text(json.dumps(metadata), encoding='utf-8')
        os.replace(temporary, path / 'session.json')

    @contextmanager
    def lock(self, path, timeout=120):
        # A lock outside the upload directory permits Windows deletion while held.
        # FileLock also coordinates separate Uvicorn processes and reentrant calls.
        with FileLock(self.root / 'locks' / (path.name + '.lock'), timeout=timeout):
            yield

    def close_stores(self, path):
        for key, store in list(self.stores.items()):
            if store.directory == path or path in store.directory.parents:
                store.close()
                self.stores.pop(key, None)

    def remove(self, path):
        # Never follow a supplied or stale symlink outside our own temp root.
        if path.parent != self.root or not DIRECTORY.fullmatch(path.name) or path.is_symlink():
            return False
        self.close_stores(path)
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            logger.warning('Temporary upload deletion pending; cleanup will retry.')
            return False

    def retired(self, path, metadata):
        pending = False
        for directory in path.iterdir():
            if not directory.is_dir() or directory.name == metadata.get('index'):
                continue
            if not re.fullmatch(r'(build|index)-[a-f0-9]{32}', directory.name) or directory.is_symlink():
                continue
            self.close_stores(directory)
            try:
                shutil.rmtree(directory)
            except OSError:
                pending = True
        return pending

    @contextmanager
    def lease(self, token, public, touch=True):
        path = self.path(token)
        if path is None:
            with public.lock:
                yield public, {'private_session':False, 'session_state':'public'}
            return
        with self.lock(path):
            metadata = self.read(path) if path.exists() else None
            if metadata and (metadata.get('deleting') or time.time() - metadata['last_used'] >= self.timeout):
                self.revoke(path)
                metadata['deleting'] = True
                self.save(path, metadata)
                deleted = self.remove(path)
                with public.lock:
                    yield public, {'private_session':False, 'session_state':'expired' if deleted else 'cleanup_pending', 'cleanup_pending':not deleted}
                return
            if not metadata or not metadata.get('index'):
                with public.lock:
                    yield public, {'private_session':False, 'session_state':'expired' if self.was_private(token) else 'public'}
                return
            directory = path / metadata['index']
            key = str(directory)
            store = self.stores.get(key)
            if store is None:
                store = IndexStore(directory, private=True)
                self.stores[key] = store
            # All uses, including encoding and materializing snippets, finish before release.
            with store.lock:
                try:
                    yield store, {'private_session':True, 'session_state':'active', 'expires_at':metadata['last_used'] + self.timeout, 'cleanup_pending':metadata.get('retired_pending',False)}
                finally:
                    if touch:
                        metadata['last_used'] = time.time()
                        self.save(path, metadata)

    def replace(self, token, rows, encoder):
        from backend import main
        path = self.path(token)
        if path is None:
            raise ValueError('Invalid session token')
        with self.lock(path):
            if (self.root / 'locks' / (path.name + '.ended')).exists():
                raise HTTPException(409, 'Session ended. Refresh the collection before uploading again.')
            old = self.read(path) if path.exists() else None
            if old and old.get('deleting'):
                raise HTTPException(409, 'Session deletion is pending. Retry End session first.')
            path.mkdir(mode=0o700, exist_ok=True)
            # A content-free revocation marker blocks stale private queries from
            # being sent to Google after expiry, including across server restarts.
            (self.root / 'locks' / (path.name + '.private')).touch()
            metadata = old or {'last_used':time.time()}
            metadata['last_used'] = time.time()
            self.save(path, metadata)
            build = path / ('build-' + uuid.uuid4().hex)
            store = IndexStore(build, encoder, private=True)
            self.stores[str(build)] = store
            (build / '.private-index').touch()
            published = False
            try:
                main.init(seed_demo=False, store=store)
                with main.closing(main.db(store)) as connection:
                    main.add_messages(connection, rows, encoder)
                    connection.execute("INSERT OR REPLACE INTO meta VALUES('dataset','Temporary upload')")
                    connection.execute("INSERT OR REPLACE INTO meta VALUES('encoder',?)", (encoder,))
                    connection.commit()
                index = main.build_index_artifacts({'dataset':'Temporary upload','revision':'session-upload'}, store)
                count = index['manifest']['messages']
                store.close()
                destination = path / ('index-' + uuid.uuid4().hex)
                os.replace(build, destination)
                # Metadata is the only publication point. A failed build never replaces it.
                metadata = {'last_used':time.time(), 'index':destination.name}
                self.save(path, metadata)
                published = True
                metadata['retired_pending'] = self.retired(path, metadata)
                self.save(path, metadata)
                return count
            except Exception:
                store.close()
                if published:
                    logger.warning('Replacement published; retired upload cleanup will retry.')
                    return count
                metadata = old or {'last_used':time.time()}
                metadata['last_used'] = time.time()
                metadata['retired_pending'] = self.retired(path, metadata)
                self.save(path, metadata)
                if not old and not metadata.get('retired_pending'):
                    self.remove(path)
                raise
            finally:
                self.stores.pop(str(build), None)

    def end(self, token):
        path = self.path(token)
        if path is None:
            return True
        with self.lock(path):
            self.revoke(path)
            if not path.exists():
                return True
            metadata = self.read(path) or {'last_used':time.time()}
            metadata['deleting'] = True
            self.save(path, metadata)
            return self.remove(path)

    def sweep(self):
        for path in self.root.iterdir():
            if not DIRECTORY.fullmatch(path.name) or not path.is_dir() or path.is_symlink():
                continue
            try:
                with self.lock(path, timeout=0):
                    metadata = self.read(path)
                    last_used = metadata.get('last_used', 0) if metadata else path.stat().st_mtime
                    if (metadata and metadata.get('deleting')) or time.time() - last_used >= self.timeout:
                        self.revoke(path)
                        self.remove(path)
                    elif metadata:
                        metadata['retired_pending'] = self.retired(path, metadata)
                        self.save(path, metadata)
            except (Timeout, FileNotFoundError):
                continue
            except OSError:
                logger.warning('Temporary upload cleanup will retry.')

    def start(self):
        self.sweep()
        def cleanup():
            while not self.stop_event.wait(self.interval):
                self.sweep()
        self.stop_event.clear()
        self.thread = threading.Thread(target=cleanup, name='upload-cleanup', daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        for store in list(self.stores.values()):
            store.close()
        self.stores.clear()


def new_token():
    return secrets.token_urlsafe(32)
