"""Multiprocess writers for the temporary annotation training shards."""
from __future__ import annotations

import gzip
import json
import re
import traceback
from contextlib import ExitStack


_JSON_STRUCTURAL_BYTES = re.compile(rb'["{}\[\]\\]')


def iter_grouped_json_entries(stream, chunk_size=4 * 1024 * 1024):
    """Yield raw ``\"key\": {molecule}`` entries from a top-level JSON object.

    The scanner only tracks JSON strings and container boundaries. Full JSON
    decoding is delegated to parser worker processes.
    """
    root_started = False
    entry = None
    in_string = False
    escaped = False
    value_started = False
    closing_stack = []

    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        cursor = 0
        for match in _JSON_STRUCTURAL_BYTES.finditer(chunk):
            position = match.start()
            token = chunk[position]
            if entry is None:
                if not root_started:
                    if token == ord("{"):
                        root_started = True
                    elif token not in b" \t\r\n":
                        raise ValueError("注释文件不是以 JSON 对象为根节点")
                    cursor = position + 1
                    continue
                if token == ord("}"):
                    return
                if token == ord('"'):
                    entry = bytearray(b'"')
                    in_string = True
                    escaped = False
                    value_started = False
                    closing_stack = []
                    cursor = position + 1
                    continue
                if token in (ord("["), ord("]"), ord("\\")):
                    raise ValueError("注释文件顶层键格式无效")
                cursor = position + 1
                continue

            entry.extend(chunk[cursor:position + 1])
            cursor = position + 1
            if in_string:
                if escaped:
                    escaped = False
                elif token == ord("\\"):
                    escaped = True
                elif token == ord('"'):
                    in_string = False
                continue

            if not value_started:
                if token == ord("{"):
                    value_started = True
                    closing_stack.append(ord("}"))
                elif token in (ord("["), ord("]"), ord("}"), ord("\\")):
                    raise ValueError("注释文件分子记录必须是 JSON 对象")
                continue

            if token == ord('"'):
                in_string = True
            elif token == ord("{"):
                closing_stack.append(ord("}"))
            elif token == ord("["):
                closing_stack.append(ord("]"))
            elif token in (ord("}"), ord("]")):
                if not closing_stack or closing_stack.pop() != token:
                    raise ValueError("注释文件中的 JSON 容器未正确闭合")
                if not closing_stack:
                    completed_entry = bytes(entry)
                    entry = None
                    yield completed_entry

        if entry is not None:
            entry.extend(chunk[cursor:])

    if not root_started:
        raise ValueError("注释文件为空或缺少 JSON 对象")
    if entry is not None:
        raise ValueError("注释文件在一个分子记录闭合前意外结束")
    raise ValueError("注释文件在根 JSON 对象闭合前意外结束")


def parse_annotation_molecule_entry(entry_bytes, retain_unannotated):
    """Decode one molecule entry and return flattened JSONL rows."""
    molecule_map = json.loads(b"{" + entry_bytes + b"}")
    if not isinstance(molecule_map, dict) or len(molecule_map) != 1:
        raise ValueError("注释文件顶层的每条记录必须对应一个 InChIKey")
    inchikey, molecule = next(iter(molecule_map.items()))
    if not isinstance(molecule, dict):
        return []

    rows = []
    for spectrum in molecule.get("spectra") or []:
        if not isinstance(spectrum, dict):
            continue
        annotation = spectrum.get("annotation")
        if not isinstance(annotation, dict):
            annotation = {}
        if not retain_unannotated and annotation.get("status") != "ok":
            continue
        record = {
            key: value for key, value in spectrum.items()
            if key != "annotation"
        }
        record["smiles"] = record.get("smiles") or molecule.get("smiles")
        record["formula"] = record.get("formula") or molecule.get("formula")
        record["inchikey"] = record.get("inchikey") or molecule.get("inchikey") or inchikey
        record["sample_id"] = record.get("sample_id") or record.get("spectrum_index")
        rows.append(json.dumps(
            {**annotation, "original_record": record},
            ensure_ascii=False,
            separators=(",", ":"),
        ))
    return rows


def write_annotation_shard_group(input_queue, result_queue, indexed_paths):
    """Serialize and compress rows routed to this writer's shard group."""
    paths = {int(index): str(path) for index, path in indexed_paths}
    counts = {index: 0 for index in paths}
    try:
        with ExitStack() as stack:
            streams = {
                index: stack.enter_context(
                    gzip.open(path, "wt", encoding="utf-8", compresslevel=1)
                )
                for index, path in paths.items()
            }
            while True:
                item = input_queue.get()
                if item is None:
                    break
                shard_index, row = item
                shard_index = int(shard_index)
                stream = streams[shard_index]
                if isinstance(row, str):
                    stream.write(row)
                else:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                stream.write("\n")
                counts[shard_index] += 1
        result_queue.put({"counts": counts})
    except BaseException:
        try:
            result_queue.put({"error": traceback.format_exc()})
        except BaseException:
            pass
        raise
