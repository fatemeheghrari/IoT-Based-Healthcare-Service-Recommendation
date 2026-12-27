# Local engineering verification

Tested using the existing workspace CPU environment and the previous local CPU reproduction of the V18.5 model, not the user's NVIDIA checkpoint.

- Formula checks and exact ALO walk / NumPy RNG state checks passed.
- Development smoke: 3 patients, K=1,2,10, seed 42, all 8 optimizers. Nine blocks; 72 searches at FE 5,050.
- Direct parity with V18.9.1 fast_serial per search: all 72 ordered lists, initial hashes, unique-list counts, budgets, all convergence checkpoints, and hybrid operator totals matched exactly.
- Resume test: removed one local test checkpoint, reran, verified 8/9 reused and exactly the missing block reconstructed; all arrays bit-for-bit equal except wall time.
- Frozen-model preparation: original dataset and catalog verified, 3,943 development and 1,057 held-out rows, 392/98 disjoint patient IDs. Local CPU development logit replay maximum absolute difference zero. Prepared test features without generating test grades or running a test search.
- Statistical unit tests on artificial 98-patient inputs: 2 Friedman and 14 Holm-corrected paired tests, Holm known-input test passed.
- Final notebook embedded script is byte-identical to standalone script. Executed notebook's single cell with the current interpreter and actual development smoke cache: all 72 searches and plots completed. Last code change prior to this notebook check was setting numerical thread counts before imports and using a multiline embedded string; no optimization equations changed.
- No held-out performance results computed locally. Full 2,536,800-search workload, Windows spawn behavior and the user's particular CUDA model replay remain to be verified on their laptop.

The prior user's benchmark confirmed fast_cpu parity on its V18.9.1 sample (14.64x median speedup on this sample), not a final performance ranking.
