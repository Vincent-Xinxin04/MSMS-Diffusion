#!/usr/bin/env python3
"""Rebase an interrupted annotation checkpoint after an exact file migration."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--old-root", required=True, type=Path)
    parser.add_argument("--new-root", required=True, type=Path)
    parser.add_argument("--backup", required=True, type=Path)
    args = parser.parse_args()

    db_path = args.db.resolve(strict=True)
    old_root = args.old_root.as_posix().rstrip("/")
    new_root = args.new_root.resolve(strict=True)
    backup_path = args.backup.resolve()
    if backup_path.exists():
        raise SystemExit(f"Backup already exists: {backup_path}")
    if backup_path == db_path:
        raise SystemExit("Backup path must differ from checkpoint path")

    with sqlite3.connect(db_path, timeout=60) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
        if row is None:
            raise SystemExit("Checkpoint has no signature")
        signature = json.loads(row[0])
        changed = {}
        for key in ("split_json", "sdf"):
            item = signature.get(key)
            if not isinstance(item, dict) or "path" not in item:
                raise SystemExit(f"Missing signature path: {key}")
            old_path = item["path"]
            if not old_path.startswith(old_root + "/"):
                raise SystemExit(f"Unexpected {key} path: {old_path}")
            new_path = new_root / old_path[len(old_root) + 1 :]
            stat = new_path.stat()
            if stat.st_size != item.get("size") or stat.st_mtime_ns != item.get("mtime_ns"):
                raise SystemExit(f"Migrated {key} does not match recorded size/mtime: {new_path}")
            changed[key] = {"old": old_path, "new": str(new_path)}
            item["path"] = str(new_path)

        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise SystemExit("SQLite quick_check failed; checkpoint unchanged")
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(backup_path) as backup:
            db.backup(backup)
        db.execute(
            "UPDATE metadata SET value=? WHERE key='signature'",
            (json.dumps(signature, ensure_ascii=False, separators=(",", ":")),),
        )
        db.commit()
    print(json.dumps({"checkpoint": str(db_path), "backup": str(backup_path), "rebased": changed}, indent=2))


if __name__ == "__main__":
    main()
