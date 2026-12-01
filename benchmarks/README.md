# Benchmarks and reports

Timing records and method reports for ed-compiler, newest first in `results/`.

| Path | Contents |
|---|---|
| [`BENCHMARK.md`](BENCHMARK.md) | Summary: current best per workload, then one row per run, with its source file |
| [`BENCHMARK_records.csv`](BENCHMARK_records.csv) | One row per measured number |
| [`results/`](results) | One folder per report (`<date>_<topic>/README.md`), with the measurements it quotes |
| [`summary/`](summary) | The first comparison reports (2026-11-21/22) |

Paths in the tables are relative to this folder. A source marked `(internal)` is a development record that is not part of the repository; the number is kept, the file is not. Raw job logs (`.out`, `.log`) are not included either. In older reports `bench/` and `explore/` refer to the repository's own folders; scripts that are no longer in the repository are named for the record only.
