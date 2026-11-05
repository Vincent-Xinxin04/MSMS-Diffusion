"""Multiprocess writers for the temporary annotation training shards."""
from __future__ import annotations

import gzip
import json
import traceback
from contextlib import ExitStack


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
