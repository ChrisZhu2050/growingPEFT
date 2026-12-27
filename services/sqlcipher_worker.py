"""Private JSON-line bridge to the separately installed SQLCipher driver."""

import json
import sys

from sqlcipher3 import dbapi2 as sqlite


def main():
    connection = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request["command"]
            if command == "open":
                connection = sqlite.connect(request["path"], timeout=30)
                if not request.get("plaintext"):
                    escaped_key = request["password"].replace("'", "''")
                    connection.execute("PRAGMA key = '" + escaped_key + "'")
                connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
                connection.execute("PRAGMA foreign_keys = ON")
                if request.get("attach"):
                    connection.execute("ATTACH DATABASE ? AS user_agent KEY ?",
                                       (request["attach"], request["password"]))
                    connection.execute("SELECT count(*) FROM user_agent.sqlite_master").fetchone()
                result = {}
            elif command in ("execute", "executemany", "executescript"):
                cursor = getattr(connection, command)(request["sql"], *(
                    [request["parameters"]] if command != "executescript" else []
                ))
                columns = [column[0] for column in cursor.description] if cursor.description else []
                rows = cursor.fetchall() if columns else []
                result = {"columns": columns, "rows": rows, "rowcount": cursor.rowcount,
                          "lastrowid": cursor.lastrowid}
            elif command in ("commit", "rollback"):
                getattr(connection, command)()
                result = {}
            elif command == "close":
                if connection is not None:
                    connection.close()
                print(json.dumps({"result": {}}), flush=True)
                break
            else:
                raise ValueError("Unknown database command.")
            print(json.dumps({"result": result}, ensure_ascii=False), flush=True)
        except (sqlite.Error, ValueError, KeyError, TypeError) as error:
            print(json.dumps({"error": type(error).__name__, "message": str(error)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
