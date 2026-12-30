"""Expose the subset of DB-API used by the app via a private SQLCipher worker."""

import base64
import json
import sqlite3
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DB_PYTHON = ROOT / ".venv-db" / "Scripts" / "python.exe"
DB_WORKER = ROOT / "services" / "sqlcipher_worker.py"


def encode_parameters(value):
    if isinstance(value, bytes):
        return {"__sqlcipher_blob__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (tuple, list)):
        return [encode_parameters(item) for item in value]
    return value


def decode_blob(value):
    if isinstance(value, dict) and set(value) == {"__sqlcipher_blob__"}:
        return base64.b64decode(value["__sqlcipher_blob__"], validate=True)
    return value


class Row(dict):
    def __iter__(self):
        return iter(self.values())

    def __getitem__(self, key):
        if isinstance(key, int):
            key = list(self.keys())[key]
        return super().__getitem__(key)


class Cursor:
    def __init__(self, data):
        self._rows = [Row(zip(data["columns"], map(decode_blob, row))) for row in data["rows"]]
        self._position = 0
        self.lastrowid = data["lastrowid"]
        self.rowcount = data["rowcount"]

    def fetchone(self):
        if self._position >= len(self._rows):
            return None
        row = self._rows[self._position]
        self._position += 1
        return row

    def fetchall(self):
        rows = self._rows[self._position:]
        self._position = len(self._rows)
        return rows

    def __iter__(self):
        return iter(self.fetchall())


class Connection:
    def __init__(self, path, password, attach=None, plaintext=False):
        if not DB_PYTHON.is_file():
            raise RuntimeError("SQLCipher environment is not installed. See the database setup instructions.")
        self._process = subprocess.Popen(
            [str(DB_PYTHON), "-X", "utf8", str(DB_WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        try:
            self._request("open", path=str(path), password=password,
                          attach=str(attach) if attach else None, plaintext=plaintext)
        except (sqlite3.DatabaseError, OSError):
            self.close()
            raise

    def _request(self, command, **data):
        if self._process.stdin is None or self._process.stdout is None:
            raise sqlite3.DatabaseError("SQLCipher worker streams are unavailable.")
        try:
            self._process.stdin.write(json.dumps({"command": command, **data}, ensure_ascii=False) + "\n")
            self._process.stdin.flush()
            line = self._process.stdout.readline()
        except (BrokenPipeError, OSError) as error:
            raise sqlite3.DatabaseError("SQLCipher worker stopped unexpectedly.") from error
        if not line:
            raise sqlite3.DatabaseError("SQLCipher worker stopped unexpectedly.")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as error:
            raise sqlite3.DatabaseError("SQLCipher worker returned an invalid response.") from error
        if "error" in response:
            exception = getattr(sqlite3, response["error"], sqlite3.DatabaseError)
            raise exception(response.get("message", "Database operation failed."))
        return response["result"]

    def execute(self, sql, parameters=()):
        return Cursor(self._request("execute", sql=sql, parameters=encode_parameters(parameters)))

    def executemany(self, sql, parameters):
        return Cursor(self._request("executemany", sql=sql, parameters=encode_parameters(list(parameters))))

    def executescript(self, sql):
        return Cursor(self._request("executescript", sql=sql))

    def commit(self):
        self._request("commit")

    def rollback(self):
        self._request("rollback")

    def close(self):
        try:
            if self._process.poll() is None:
                self._request("close")
        finally:
            if self._process.stdin:
                self._process.stdin.close()
            if self._process.stdout:
                self._process.stdout.close()
            self._process.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc_value, _traceback):
        if exc_type is None:
            self.commit()
        else:
            self.rollback()
