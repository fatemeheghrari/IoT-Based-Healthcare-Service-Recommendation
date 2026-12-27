# V18.10 Final Experiment — Healthcare IoT service selection (simulation)

## Frozen confirmatory protocol

- Dataset: the original, unmodified 5,000-row CSV; 490 patient identifiers.
- Patient-grouped 80/20 split (GroupShuffleSplit, seed 42), yielding 3,943 development rows from 392 patients and 1,057 test rows from 98 disjoint patients. This is a split of patient IDs, not exactly 4,000/1,000 observations.
- Catalog: the previous V18.3 56 simulated services and 16 need dimensions; the original services.txt is required. Service eligibility, direct/partial coverage, history requirements, priorities and pairwise distances are unchanged.
- CA-NCF: V18.5 selected configuration from trial 26 (30 trials, 3 grouped development folds), 32-dimensional embeddings, hidden 256-128-64, learning rate 0.002720521304029352, batch 64, dropout 0.2805359400628581, weight decay 9.749881335858078e-06, loss mixing alpha 0.5277798749036826, no class weighting, 66 refit epochs. Mean validation NDCG 0.9245075537578312 is a development result.
- V18.4/5 risk model and calibrator, normalization centers/scales, novelty counts, and fitted network are reused, not retrained. The runtime verifies service ordering, metadata, full-training row IDs, version tag, parameter values, development refit logits and novelty against V18.6. A Float32 cross-device replay tolerance (rtol=1e-5, atol=2e-5) is permitted; score optimization remains Float64. A missing/mismatched model or health cache stops execution rather than silently fitting another.
- V18.9.1 parity-tested fast CPU generator and ranked-list score, exact integer ALO walk and Float64 calculations. Four independent process workers default. The fixed network may perform inference on the RTX 2050 using the original CUDA setup. It is not trained again.
- Eight optimizers: WOA, GWO, HHO, SCA, TLBO, MFO, ALO, ALO-MFO. Common eligibility, scoring, representation, population 50 and logical FE 5,050 including 50 initial candidates. Each method submits exactly the same number of candidate evaluations, including duplicates, any HHO retries and hybrid local/recovery operations. Memoization of repeated decoded lists does not reduce the logical budget. Search stops by FE, so 100 population-sized update intervals should not be interpreted as exactly 100 internal algorithm steps for HHO.
- K=1,...,10; optimization seeds 42,...,71. The initial matrix and tie permutation are generated with NumPy default_rng([seed, original_row, K]) and shared across all methods. Each method has its original independent stream based on [seed, original_row, K, 100+method_index], with ablations sharing the hybrid stream.
- Final workload: 10,570 row/K blocks × 30 seeds × 8 optimizers = 2,536,800 searches and 12,810,840,000 logical FEs. Every row and K is required. No partial output is labeled a final comparison.
- Two deterministic controls NCF (relevance-only top-K) and Greedy (prefix fitness construction), descriptive only, are not treated as stochastic optimizers or included in the eight-method significance tests.

## Objectives and metrics

For an ordered feasible list L=(s1,...,sk), normalized discount d_i = (1/log2(i+1)) / sum_j 1/log2(j+1). All selected services are eligible and distinct.

1. Relevance = sum_i d_i × frozen NCF sigmoid(logit_si).
2. Diversity = average pairwise distance across unordered service pairs. Distance = 1 - (0.5 × category-match + 0.5 × feature-set Jaccard similarity). Undefined at K=1 (excluded, not replaced by zero).
3. Novelty = mean across selected services of log2((N+1)/(n_s+1))/log2(N+1), where N=392 development patients and n_s is the number of development patients with at least one grade >=2 for service s.
4. Priority = sum_i d_i × (0.30 × catalog static priority + 0.70 × maximum available directly covered need).
5. Coverage = sum_j q_j × max_i A[si,j] / sum_j q_j. Missing needs contribute zero; undefined when the denominator is zero.

Fitness is a *scalarized weighted multi-objective utility*, not a Pareto-front metric. With frozen risk probability p, interpolate between [0.30,0.20,0.15,0.15,0.20] and [0.35,0.10,0.05,0.30,0.20] using p. Disable undefined components and renormalize weights. Novelty and coverage are normalized to [0,1]. No weights are fitted on held-out outcomes.

Relevance grades are simulated 0–3 using V18.3's unchanged reference rules, with invalid services assigned -1. Grade >=2 is a binary positive. Precision = TP/K, Recall = TP/number of eligible positives (undefined for no positives), F1 = 2TP/(K+number of positives). NDCG uses graded gain 2^grade-1, discount 1/log2(i+1), ideal eligible ranking and undefined score when ideal DCG is zero. No test grades are passed to workers. The test grades are generated only after every search is complete; cutpoints are fitted from development patients. Test context features use only the current and earlier records of the same patient; their normalization/reference values and novelty are fixed from development. This is a retrospective, synthetic benchmark, not evidence of clinical efficacy or safety.

At each K, mean over the 30 seeds within a record, then mean across records within a patient, then mean over patients. Overall results first average each patient's available K-specific means, then average patients. K=1 is excluded from overall diversity. Missing metrics are not imputed; by_k.csv includes valid patient counts for every metric. The primary metrics are Fitness and NDCG, with all others reported as secondary descriptive outcomes. Higher values are desirable within their definitions, but objectives can conflict. No metric is changed to force ALO-MFO to win.

## Statistical analysis

On full completion only: Friedman tests for all eight algorithms separately for Fitness and NDCG using paired patient-level overall means; Holm correction across the two omnibus p-values. Seven two-sided Wilcoxon signed-rank comparisons of ALO-MFO against each baseline per primary endpoint (14 tests total, one Holm family). Differences within 1e-12 are treated as numerical ties for paired tests. Report paired mean and median differences, wins/ties/losses, signed rank-biserial effect size and unadjusted descriptive 95% patient-bootstrap percentile intervals (10,000 resamples, fixed seeds). Seeds and records from one patient are not treated as independent patients. Comparisons are paired on common nonmissing patient scores. Report unfavorable outcomes as well.

K=1 and K=2 enumeration is a separate diagnostic, reporting mean gap and hit rate versus exact optimal ordered feasible lists. It is performed after search and cannot seed or guide a method. Convergence is reported at FE=50,250,500,1000,2000,3000,4000,5050.

The ablation protocol is intentionally development-only. Optional mode 'ablation' repeats the same 15-patient V18.9 development sample, seeds 42–44 and all K for ALO-MFO and five unchanged variants: FixedOperators, NoLocal, NoRecovery, NoOpposition, NoLevy (2,700 searches). Previously completed V18.9 ablation results can be retained; do not select a new variant or weights after evaluating the held-out results.

## Installation and execution

Use your existing Windows Python 3.12 Healthcare IoT kernel (NumPy, pandas, SciPy, scikit-learn, xgboost, joblib, PyTorch; matplotlib). Keep the original data, catalog, V18.5 model/cache and V18.6 reference files in place. Only load your own trusted joblib/model files. Do not copy random serialized models from external sources.

Place V18_10_Final_OneCell.ipynb in C:\Healthcare_IoT\V18_3\results_v18_3 (the directory used by the V18.9.1 benchmark), open in JupyterLab with the Python 3.12 Healthcare IoT kernel, and execute its single cell with Shift+Enter. Default MODE="smoke" uses three development records, K=1/2/10, seed 42, eight methods (72 searches, nine blocks); no test features/grades are accessed. After "V18.10 smoke completed", change only MODE to "full", then rerun the cell. MODE="full" is the complete, final 1057-record protocol, not the smoke test. Do not change the configuration after seeing final results.

If automatic detection fails, set the following at the top of the notebook (raw Windows string paths):
- SOURCE_FOLDER: V18.6 full directory containing development_inputs.npz, development_grades.npz and refit_reference.npz. Your prior log identified C:\Healthcare_IoT\V18_3\results_v18_3\results_v18_6\full_cuda_c289f8993ab8.
- PROJECT_FOLDER: directory containing healthcare_iot_target_dataset_5000.csv and services.txt.
- FEATURE_FOLDER: original features_c289f8993ab8 directory containing fold3.npz and health.joblib.
- MODEL_FILE: original or V18.6-recovered full network.pt that matches refit_reference.npz.
- OUTPUT_FOLDER: optional custom result root. Use a disk with ample free space.
- INFERENCE_DEVICE: auto, cuda, cpu. Keep unchanged while resuming. Inference is performed once; subsequent optimization uses CPU.
- WORKERS: 4 by default; change only for resource availability, not to influence results.

CLI equivalent from the project directory (if using direct script instead of notebook):

    py -3.12 -u V18_10_Final.py --mode smoke
    py -3.12 -u V18_10_Final.py --mode full --workers 4

Optional --src, --root, --features, --model and --output are corresponding options; --device auto|cpu|cuda. To stop gracefully, use the notebook's Interrupt Kernel action once and wait for active blocks to finish. Do not start a second instance. Resume by rerunning the same full configuration. A hard shutdown may lose up to four active blocks but not completed atomic NPZ files. If an abrupt shutdown leaves RUNNING.lock, first verify no script or worker is still running, then remove only that stale lock and rerun. No need to delete checkpoints. If a checkpoint is corrupt, do not mix it with another run; preserve the file for diagnosis. A change to code/data/model/software/inference device creates a separate signature directory.

The notebook embeds the standalone script and launches the exact kernel interpreter in a child process. The CPU pool uses Windows-compatible spawn and one numerical-library thread per worker. Only four row/K blocks are in flight, avoiding construction of millions of jobs in RAM. Each block contains 30 seeds × 8 methods for full mode, preserving all ordered lists, trace checkpoints, common initialization hashes, logical budget, unique evaluations, and operator counts in compressed NPZ. A block is atomic. Progress displays completed blocks and an approximate session ETA; it varies with K/temperature/other load. Benchmark median suggests roughly 55 hours for the main full workload, but this is an extrapolation from 72 searches on the laptop, not a measured final duration. The actual run may be substantially longer. Keep laptop plugged in, allow ventilation, avoid sleep during long runs. User can pause and resume.

## Outputs (results_v18_10/<V18.6 run>/<mode_signature>/)

| File | Meaning |
|---|---|
| config.json, provenance.json | Frozen method/data/model/environment setup, fingerprints, source paths |
| progress.json, checkpoints/ | Resume state, per-row/K compressed arrays |
| test_inputs.npz and manifest | Frozen test context and model outputs, no grades |
| test_grades.npz | Held-out simulated grades, created after search |
| overview.csv | Eight main algorithm overall patient mean metrics and total FE |
| comparison.csv | Eight algorithms plus diagnostic NCF and Greedy |
| by_k.csv | All K-wise means and valid patient counts |
| by_record.csv | All original row/K/method seed means |
| patient_by_k.csv / patient_overall.csv | Patient-level paired statistics input |
| seed_by_k.csv / seed_summary.csv | Per-seed patient-macro estimates |
| convergence.csv / convergence.png | Patient-macro best-so-far Fitness at fixed FE |
| oracle.csv | Exact K1/K2 gap and hit metrics |
| operator_totals.csv | Hybrid operator counts averaged over seeds/rows/patients |
| friedman.csv / wilcoxon_holm.csv | Paired full-only confirmatory tests |
| ranking_metrics.png / objectives.png | Metric and objective vs K figures |
| ablation.csv | Optional development ablation only |
| COMPLETE.json | Created only after all blocks and report successfully finish |

Send overview.csv, by_k.csv, comparison.csv, friedman.csv, wilcoxon_holm.csv, convergence.csv, config.json, COMPLETE.json, and the figures after full completion. There is no need to send the large checkpoints unless debugging. No full held-out numerical result is claimed by this package before the user's full run.

