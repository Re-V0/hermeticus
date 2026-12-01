# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Stand-in for llama-bench: one JSONL result per (ubatch, flash-attn) combination and test type.
Speeds are made up but deterministic: prefill grows with ubatch and FA, generation prefers ub=256."""
import json
import os
import sys
import time

args = sys.argv[1:]


def values(flag, default):
    return args[args.index(flag) + 1].split(",") if flag in args else [default]


if "-m" not in args:
    print("error: no model", file=sys.stderr)
    sys.exit(1)
for ub in values("-ub", "512"):
    for fa in values("-fa", "auto"):
        fa_i = {"on": 1, "off": 0, "auto": -1}[fa]
        base = {"n_ubatch": int(ub), "n_batch": int(values("-b", "2048")[0]), "flash_attn": fa_i,
                "type_k": values("-ctk", "f16")[0], "type_v": values("-ctv", "f16")[0], "n_gpu_layers": 99,
                "split_mode": "layer", "tensor_split": "0.00", "n_cpu_moe": 0, "n_depth": int(values("-d", "0")[0])}
        pp = int(ub) * 0.2 + (20 if fa_i == 1 else 0)
        tg = 14.0 - abs(int(ub) - 256) / 100 + (0.5 if fa_i == 1 else 0)
        for n_prompt, n_gen, ts in ((512, 0, pp), (0, 64, tg)):
            time.sleep(float(os.environ.get("FAKE_BENCH_DELAY", "0.05")))
            print(json.dumps({**base, "n_prompt": n_prompt, "n_gen": n_gen, "avg_ts": ts, "stddev_ts": 0.1}),
                  flush=True)
