# Compute plan — INTERIM (benchmark interrupted on purpose, 2026-12-04 15:04)

`python -m pd_eeg benchmark --config configs/core.yaml` (run `full_1bc25b03`, N = 113, 50 outer partitions) was started at
14:35 and stopped at 15:04 at the user's request (end of session), during MLP screening for the band matrix. The numbers below
are **file-timestamp measurements of a single outer partition (repeat 0, fold 0), single core**, Windows laptop (20 logical CPUs,
one BLAS thread). They are partial; re-run the benchmark to get the full table and the permutation costs. Only timings were recorded:
no predictive performance was viewed and the benchmark partitions are discarded.

| matrix | class | predict (nested CV, primary grid) | screen (extended library + boot regime) |
|---|---|---|---|
| channel (720 features) | elastic_net | ~30 s | ~1 min 41 s |
| channel | tree | ~4 s | ~38 s |
| channel | mlp | ~1 min 23 s | ~10 min 21 s |
| region (60) | elastic_net | ~2 s | ~15 s |
| region | tree | ~1 s | ~9 s |
| region | mlp | ~51 s | ~7 min 21 s |
| band (12) | elastic_net | <1 s | ~1 s |
| band | tree | ~1 s | ~7 s |
| band | mlp | ~1 min 40 s | > 4 min 28 s (interrupted) |

**Interim extrapolation (lower bound):** predict + screen ≈ 30 min per outer partition across all 9 procedures → ≈ 25 CPU-hours
for 50 partitions, about 80% of it MLP screening. With 20 local cores that would be about 1.5–2 h wall-clock if run in parallel.

**Not yet measured:** `explain` (refits of up to 200 models per set + 30 grouped permutations per group), one H1 shuffle
(EN + tree x 3 matrices, 1 repeat = 5 partitions; 1,000 intended), one explanation-null shuffle (EN, channel, 1 repeat;
100 intended), bootstrap refits (200 recipes), ICA variant. These decide whether any scope reduction is needed.
No reduction is proposed yet.

Re-run: `python -m pd_eeg benchmark --config configs/core.yaml` (≈ 1 h+; it deletes its own scratch partitions first).
