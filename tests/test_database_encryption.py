import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from services import database_key, migrate_databases, training_db
from services.sqlcipher_bridge import Connection


class DatabaseEncryptionTests(unittest.TestCase):
    def test_migration_preserves_data_and_protects_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "database.db"
            with closing(sqlite3.connect(path)) as original, original:
                original.execute("CREATE TABLE example (id INTEGER PRIMARY KEY, value TEXT)")
                original.execute("INSERT INTO example (value) VALUES (?)", ("private test value",))
                original.execute("CREATE INDEX example_value ON example(value)")
                original.execute("PRAGMA user_version=7")
            self.assertEqual(migrate_databases.migrate(path, "test-password"), "migrated")
            backup = path.with_name(path.name + ".plaintext-backup")
            with closing(sqlite3.connect(backup)) as original:
                self.assertEqual(original.execute("SELECT value FROM example").fetchone()[0], "private test value")
            with closing(sqlite3.connect(path)) as plain:
                with self.assertRaises(sqlite3.DatabaseError):
                    plain.execute("SELECT value FROM example").fetchone()
            with closing(Connection(path, "test-password")) as encrypted:
                self.assertEqual(encrypted.execute("SELECT value FROM example").fetchone()[0], "private test value")
                self.assertEqual(encrypted.execute("PRAGMA user_version").fetchone()[0], 7)
                self.assertIsNotNone(encrypted.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND name='example_value'"
                ).fetchone())
            self.assertNotIn(b"private test value", path.read_bytes())
            with self.assertRaises(sqlite3.DatabaseError):
                Connection(path, "wrong-password")
            self.assertEqual(migrate_databases.migrate(path, "test-password"), "already encrypted")

    def test_migration_failure_does_not_replace_original(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "database.db"
            with closing(sqlite3.connect(path)) as original, original:
                original.execute("CREATE TABLE example (value TEXT)")
                original.execute("INSERT INTO example VALUES ('preserved')")
            with patch.object(migrate_databases, "Connection", side_effect=sqlite3.DatabaseError("test failure")):
                with self.assertRaises(sqlite3.DatabaseError):
                    migrate_databases.migrate(path, "test-password")
            with closing(sqlite3.connect(path)) as original:
                self.assertEqual(original.execute("SELECT value FROM example").fetchone()[0], "preserved")
            self.assertFalse(path.with_name(path.name + ".plaintext-backup").exists())
            self.assertEqual(list(Path(directory).glob("*.encrypted")), [])

    def test_backup_copies_committed_wal_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "database.db"
            backup = Path(directory) / "backup.db"
            with closing(sqlite3.connect(path)) as original:
                original.execute("PRAGMA journal_mode=WAL")
                original.execute("PRAGMA wal_autocheckpoint=0")
                original.execute("CREATE TABLE example (value TEXT)")
                original.execute("INSERT INTO example VALUES ('wal value')")
                original.commit()
                original.execute("BEGIN IMMEDIATE")
                migrate_databases.backup_plaintext(path, backup)
                original.rollback()
            with closing(sqlite3.connect(backup)) as copied:
                self.assertEqual(copied.execute("SELECT value FROM example").fetchone()[0], "wal value")

    def test_application_configuration_uses_encrypted_storage(self):
        import web_app

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.db"
            with patch.object(training_db, "TRAIN_DB", train), \
                    patch.object(training_db, "USER_DB", root / "user.db"), \
                    patch.object(web_app, "preload_default_model"), \
                    patch.dict(os.environ, {database_key.ENVIRONMENT_VARIABLE: "test-password"}):
                with TestClient(web_app.app) as client:
                    saved = client.post("/api/configs", json={
                        "provider": "Example", "license_key": "test-provider-key",
                        "base_url": "https://example.invalid", "model": "test-model",
                    })
                    self.assertEqual(saved.status_code, 200, saved.text)
                    listing = client.get("/api/configs").json()
                    self.assertEqual(listing[0]["provider"], "Example")
                    self.assertNotIn("test-provider-key", str(listing))
                    self.assertNotIn(b"test-provider-key", train.read_bytes())
                    self.assertEqual(client.delete("/api/configs/Example").status_code, 200)

    @unittest.skipUnless(sys.platform == "win32", "DPAPI is available on Windows")
    def test_dpapi_protected_key_round_trip(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(database_key, "KEY_FILE", Path(directory) / "key"), \
                patch.dict(os.environ, {database_key.ENVIRONMENT_VARIABLE: "test-password"}):
            database_key.remember_password()
            self.assertNotIn(b"test-password", database_key.KEY_FILE.read_bytes())
            del os.environ[database_key.ENVIRONMENT_VARIABLE]
            self.assertEqual(database_key.get_password(), "test-password")


if __name__ == "__main__":
    unittest.main()
