# Task 5 evidence and offline replay

Run the commands below from the repository root with the project environment activated. Each command requires a new output directory. Both use only local files.

```sh
python experiments/submission/verify_scores.py runs/review
sh experiments/submission/replay_diagnostics.sh runs/diagnostics-worktree
```

The verifier reconstructs all ten sources, builds the index for each version, checks all 60 ordered retrieval lists against the archived ranking digest, and independently scores the saved model answers with the teacher's code. Its output includes every ranked chunk, source, answer and correctness flag. The second command creates an isolated copy, repeats the score verification and regenerates stage-specific analyses. The final paired results and comparison ledger are under `runs/diagnostics-worktree/runs/V8-live-01/comparison/`. The historical V3b five-row ledger supplies the early rows for the later comparison scripts. The verifier independently checks the metrics for those five versions as well.

| Files | Purpose |
|---|---|
| [Version records](evidence) | One byte-identical teacher results.csv per completed version, source freeze metadata, process timing and a portable copy of the Runner log. Only the local project prefix on the CSV destination line was removed from the logs. B0 uses the successful second run. |
| [Fingerprints](provenance.json) | Digests of original and portable logs, original answers, assembled source and ordered offline rankings. The live CSV stores distinct source filenames and the hit flag. The exact passage order is reconstructed from the frozen student code. |
| [Official scores](official_scores.csv) | All task scores, parent versions, counts per question category, usage callbacks, teacher cost estimates, elapsed times and historical test counts. The component descriptions are in English. |
| [V8 development](development) | Initial 37/46 source snapshot, regression tests and offline summary alongside the 38/46 final offline summary. Only the final snapshot produced the V8 live CSV. |
| [Historical scripts](historical_scripts) | Preserved copies of the V1 table audit, V2 structural/paired analyses and preflight, the V3b ledger builder, V4–V8 comparison scripts, surviving launcher snapshots and the failed first B0 observer/diagnostic scripts. The V3–V8 feature audits are one directory above. |
| [Synthetic checks](../generalization) | Frozen independent HTML and gold facts, import-isolated scoring and small period, unit and quota counterexamples. Outputs kept under observed/ are offline retrieval diagnostics. |

The scripts labelled as preflight, live launchers or the first B0 observer record earlier experimental conditions. Some expect earlier source layouts, credentials or a network connection. The offline replay uses the analytical scripts and previously saved real responses. It does not execute those historical launch or preflight paths. A new paid run is unnecessary for verifying a reported grade.

The repository root contains the submission entry point. The individual files named B0.py through V8.py under experiments/ hold only the student region. Use run_ablation.py to assemble a runnable file with the teacher prefix and protected code. Historical Chinese investigation notes remain in experiments/ and describe each stage at the time it was conducted.
