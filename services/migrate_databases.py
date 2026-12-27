"""Migrate plaintext SQLite databases to SQLCipher without deleting the originals."""

import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from services import database_key, training_db
from services.sqlcipher_bridge import Connection


def backup_plaintext(path: Path, backup: Path):
    with backup.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(backup)) as destination:
        source.backup(destination)
        if destination.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("Plaintext backup integrity check failed.")


def migrate(path: Path, password: str):
    if not path.exists():
        return "absent"
    with path.open("rb") as file:
        if file.read(16) != b"SQLite format 3\0":
            with closing(Connection(path, password)) as encrypted:
                if encrypted.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError("Encrypted database integrity check failed.")
            return "already encrypted"
    backup = path.with_name(path.name + ".plaintext-backup")
    if backup.exists():
        raise FileExistsError(f"Backup already exists: {backup}")
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".encrypted", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with closing(sqlite3.connect(path, timeout=1)) as original:
            original.execute("BEGIN IMMEDIATE")
            if original.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("Plaintext database integrity check failed.")
            with closing(Connection(path, password, plaintext=True)) as source:
                source.execute("ATTACH DATABASE ? AS encrypted KEY ?", (str(temporary), password))
                source.execute("SELECT sqlcipher_export('encrypted')")
                version = source.execute("PRAGMA user_version").fetchone()[0]
                app_id = source.execute("PRAGMA application_id").fetchone()[0]
                source.execute(f"PRAGMA encrypted.user_version = {int(version)}")
                source.execute(f"PRAGMA encrypted.application_id = {int(app_id)}")
                source.commit()
                tables = [row[0] for row in source.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )]
                for table in tables:
                    name = '"' + table.replace('"', '""') + '"'
                    before = source.execute(f"SELECT count(*) FROM main.{name}").fetchone()[0]
                    after = source.execute(f"SELECT count(*) FROM encrypted.{name}").fetchone()[0]
                    if before != after:
                        raise sqlite3.DatabaseError(f"Migration row count mismatch in table {table}.")
                source.execute("DETACH DATABASE encrypted")
            with closing(Connection(temporary, password)) as encrypted:
                if encrypted.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError("Encrypted database integrity check failed.")
                if encrypted.execute("PRAGMA cipher_integrity_check").fetchone() is not None:
                    raise sqlite3.DatabaseError("Encrypted database cipher integrity check failed.")
            backup_plaintext(path, backup)
            original.rollback()
        os.replace(temporary, path)
        return "migrated"
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    password = database_key.get_password()
    for path in (training_db.USER_DB, training_db.TRAIN_DB):
        print(f"{path.name}: {migrate(path, password)}")
    training_db.initialize()


if __name__ == "__main__":
    main()
