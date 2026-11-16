#!/usr/bin/env python3
"""在 Python 3.11 CDDD 环境中提供常驻的编码和解码服务。"""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout

import numpy as np
from jax_cddd.inference import CDDDModel


def main() -> int:
    with redirect_stdout(sys.stderr):
        model = CDDDModel(warmup=False)
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        try:
            request = json.loads(line)
            operation = request.get("operation")
            if operation == "encode":
                with redirect_stdout(sys.stderr):
                    result = np.asarray(
                        model.seq_to_emb(request["smiles"]), dtype=np.float32,
                    )
                response = {"result": result.tolist()}
            elif operation == "decode":
                embeddings = np.asarray(request["embeddings"], dtype=np.float32)
                with redirect_stdout(sys.stderr):
                    result = model.emb_to_seq(
                        embeddings,
                        beam_width=int(request["beam_width"]),
                        num_top=int(request["num_top"]),
                    )
                response = {"result": result}
            elif operation == "close":
                print(json.dumps({"closed": True}), flush=True)
                break
            else:
                raise ValueError(f"未知 CDDD 操作：{operation}")
        except Exception as exc:
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
