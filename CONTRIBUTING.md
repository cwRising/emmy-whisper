# Contributing

## Ground rule for numbers

Every number in this repository comes from a script in `scripts/` and ships with the environment it was measured
in. A pull request that adds or changes a result includes the result JSON (or the command and full output).
Results that cannot be reproduced from a committed script are not merged.

## Running checks

```bash
make all test emulate          # CPU: native front end, its tests, CUDA kernel logic
bash scripts/setup_gpu_box.sh  # GPU machine from scratch: environment, build, first two checks
bash run_all.sh                # GPU: every stage, then results/SUMMARY.md
```

## Reporting a failure

Use the "Backend failure or accuracy regression" issue template. Include the command, the `error` field (or the
error next to the eager baseline) and `results/environment.txt`. If it reproduces with a single op or block outside
this repository, it belongs upstream at [cloudrift-ai/emmy](https://github.com/cloudrift-ai/emmy) as well; link the
two issues.

## Code style

- C: C11, `-Wall -Wextra -Wpedantic` clean. C++: C++17, same flags. CUDA: no warnings under `nvcc -O3`.
- Python 3.12+, one script per stage, results through `emmy_whisper.common.Record` and `save()`.
- A failure is data: catch it, record the traceback, keep going.
