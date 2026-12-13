"""Resources owned by one immutable dataset or temporary upload generation."""
from pathlib import Path
import sqlite3
import threading
import numpy as np


class ManagedConnection(sqlite3.Connection):
    owner = None

    def close(self):
        try:
            super().close()
        finally:
            if self.owner is not None:
                self.owner.connections.discard(self)


class IndexStore:
    def __init__(self, directory, encoder='hashing-v1', private=False):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / 'recalltree.sqlite3'
        self.encoder = encoder
        self.private = private or (self.directory / '.private-index').exists()
        self.cache = None
        self.connections = set()
        self.lock = threading.RLock()

    def connect(self):
        connection = sqlite3.connect(self.database, check_same_thread=False, factory=ManagedConnection)
        connection.owner = self
        connection.row_factory = sqlite3.Row
        self.connections.add(connection)
        try:
            connection.execute('PRAGMA journal_mode=WAL')
            return connection
        except Exception:
            connection.close()
            raise

    def close_cache(self):
        if self.cache is not None:
            vectors = self.cache.get('vectors')
            if isinstance(vectors, np.memmap):
                vectors._mmap.close()
            self.cache = None

    def close(self):
        # The caller holds the dataset/session lease until its response is materialized.
        with self.lock:
            for connection in list(self.connections):
                connection.close()
            self.close_cache()
