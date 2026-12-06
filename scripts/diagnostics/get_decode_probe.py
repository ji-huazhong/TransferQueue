# SPDX-License-Identifier: Apache-2.0
"""Compare CPU return construction; buffers are untouched, with no transport."""

import argparse
import json
import time

import numpy as np
import torch
from tensordict import TensorDict

from transfer_queue.rust.client import _decode, _decode_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["container-first", "fields-first"])
    args = parser.parse_args()
    count, width, columns = 4096, 32768, 15
    schema = [
        {
            "name": str(column),
            "kind": "tensor",
            "dtype": "float32",
            "layout": {"format": "dense", "shape": [width], "size": width * 4},
        }
        for column in range(columns)
    ]
    payload = [np.empty(count * width * 4, dtype=np.uint8) for _ in schema]
    for round_number in range(1, 5):
        elapsed = []
        for _ in range(100):
            start = time.perf_counter()
            if args.mode == "container-first":
                result = _decode(schema, payload, count)
                items = list(result.items())
            else:
                result = _decode_fields(schema, payload, count)
                items = result.items()
            for name, column in items:
                if isinstance(column, torch.Tensor) and not column.is_nested and column.ndim > 1:
                    result[name] = torch.nested.nested_tensor_from_jagged(
                        column.flatten(0, 1), torch.arange(count + 1) * column.shape[1]
                    )
            if args.mode == "fields-first":
                result = TensorDict(result, batch_size=[count])
            elapsed.append(time.perf_counter() - start)
            assert all(value.is_nested and value.values().shape == (count * width,) for value in result.values())
            del result
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "round": round_number,
                    "calls": len(elapsed),
                    "first_call_seconds": elapsed[0],
                    "seconds_per_call": sum(elapsed) / len(elapsed),
                    "scope": "CPU decode and return construction; no payload touch, network or public API",
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
