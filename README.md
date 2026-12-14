# VERA

This repository accompanies the paper *"Evaluating intrinsic and post-hoc audit artifacts for imputation of mixed-type health data"* (Health Information Science and Systems). This is release v2.0.0. The paper names the release and the commit it was prepared against; that pair is the citable identity of this tree.

![The VERA evaluation protocol](docs/figure/Fig_vera.png)

*The five-axis protocol at a glance. Full caption, the vector original and its checksum: [`docs/figure/`](docs/figure/). The figure is the authors' own work and is not covered by the MIT license below.*

## What is here

- **VERA**, the five-axis evaluation protocol: structural recovery, stability alignment, behavioral faithfulness, leakage-risk discrimination and resource cost (`experiments/`).
- **TAP**, the training-free comparator, and **SNI**, the imputer under test (`sni/`).
- The missingness simulator and its specification (`missingness/`, `configs/missingness.yaml`), and the benchmark harness with the baseline imputers (`baselines/`).
- The data layer (`data_layer/`): the build scripts for the MIMIC-IV, eICU, NHANES and CDC2022 tables and the extraction scripts for MIMIC-IV and eICU. The extraction scripts read their database connection settings from environment variables. There is no build script for the AutoMPG, Communities and Crime and Concrete tables.
- The synthetic tables of the recovery axis and the scripts that generated them (`synthetic/`). The script that generated the Interaction-XOR tables imports a module of the pre-audit code base that is not part of this release; it is included as the record of how those tables were made.
- The aggregate result files from which the numbers in the paper are generated (`results/`), under the paths that the paper cites. `docs/public_release_list.tsv` lists every file published under `results/` and `synthetic/` and the three rule documents under `docs/`, each with its size and SHA-256. In the published copies, paths under the home directory of the account that produced the files are replaced: the project root by `<workspace>`, any other directory by `<private>`. `BUILD_REPORT.json` records each file changed in this way with its SHA-256 before and after.
- Every prospectively specified decision-rule document with its original commit evidence (`prereg_archive/`), and the corrections ledger to which the ledger ids in Online Resource 1 point (`docs/corrections_ledger.md`). The code cites the rule documents by their original paths under `docs/`; in this tree they are inside the archives of `prereg_archive/`. Three of them have had text added since they were archived and are also under `docs/` in their current version (`docs/T42_leakage_rules.md`, `docs/T44_downstream_rules.md`, `docs/T53_tap_family_rules.md`); the archived versions are unchanged.
- The generators of the tables and figures of the paper (`reporting/`). Fig. 1 and four tables have no generator. Fig. 1 is a drawing, not the output of a script; `docs/figure/` holds it. `reporting/fig_vera.py` drew an earlier version: the paper does not use its output, and two files it reads are not in this release. Table 1 of the paper is written by hand, and so are three tables of Online Resource 1: those on what each permutation readout is scored against, on the generating regimes of the synthetic tables, and on the construction of the injected columns.

## Three names in the tables and the result files

- `decoy`. The rule documents, the code and the result files call one class of injected column `decoy`. The paper calls the same class the discrepancy control.
- `epochs_run`. In the training-length comparison files under `results/T2b_tabcsdi_budget/`, the column `epochs_run` counts scheduler steps. For TabCSDI this is one more than the number of epochs trained. For SNI it is the sum over all predictors, each counted in the same way, and `epochs_per_model` is that sum divided by the number of predictors. The paper prints the number of epochs trained. Comments in `tests/tabcsdi_epoch_probe.py` and `experiments/budget_panel.py` describe these runs as they were first read and are left as written; entry B102 of the corrections ledger states what the stored records show.
- `urine_output_min`. In the eICU table this column is not a minimum: it is a sum of recorded urine volumes over the stay, which the extraction query does not confine to the first 24 hours. In the MIMIC-IV table the column of the same name is the smallest hourly total of all output events, not of urine alone. The provenance note of the eICU table in `configs/datasets.yaml` and comments under `data_layer/` say that a cap of 1,400 mL/h is carried for the evaluation layer and that raw, clipped and log conventions are to be reported. No cap is applied and that comparison was not made. These texts are left as written; entry B104 of the corrections ledger states what was done.

## Provenance and the evidence bundle

This is a single-commit tree. The development history contains restricted-access derived tables (MIMIC-IV and eICU, both under data use agreements) and is retained privately; it is available to the editors on request.

`prereg_archive/` preserves every rule document together with its original commit hashes, the attestation texts from the commit bodies, and a manifest. Commit hashes of rule documents cited in the paper refer to this bundle. Online Resource 1 also cites four commits of code and says so where it cites them; they belong to the development history and are not part of the bundle. A commit hash fixes the content of the bundle, but a hosting account is not an archive: whoever controls the account can replace the history. We therefore claim no independent anchor for the dates of the rule documents, and no independent archival deposit has been made.

## What is not here

- The benchmark tables. `configs/datasets.yaml` gives the path, the columns and the provenance note of each.
  - MIMIC-IV and eICU: access is restricted. Obtain credentials through PhysioNet and run the extraction and build scripts in `data_layer/`. Each extraction script draws 5,000 stays at random without a fixed seed, so a new extraction is a different sample of stays and does not reproduce the tables used for the paper. The MIMIC-IV build script reads the extract from the path given in the environment variable `MIMIC_RAW_CSV`. The eICU build script does not read the extract itself: it reads `eICU_complete.csv`, the rows of the extract in which no value is missing, from the directory named by the environment variable `SNI_R0_DATA`. This release has no script for that step.
  - NHANES and CDC2022: built from public files by `data_layer/build_nhanes.py` and `data_layer/build_eicu_cdc.py`.
  - AutoMPG, Communities and Crime and Concrete: derived from the UCI Machine Learning Repository. This release has no build script for them.
- Trained model weights. Those of the models trained on the MIMIC-IV and eICU tables are derivatives of restricted data. Given the same table, the models can be retrained from the code, the seeds and the environment lock, on the device declared for each method in `configs/scheduling.yaml` and with the BLAS thread settings that the entry points enforce. SNI's results depend on the device and on the thread count (Online Resource 1), and we do not claim that a retraining on another machine gives identical weights.
- Frozen mask files. Those of the MIMIC-IV and eICU tables are derived from restricted data. A mask is determined by its table, by the mechanism specification and the seed in `configs/missingness.yaml`, and by the row order. The masks used for the paper were generated under profile `clinical_v1` with shuffled row order: `python -m missingness.cli generate` takes `--profile clinical_v1 --row-order shuffle` for this, and its default row order is `as_is`. `data_manifests/masks_sha256_manifest.json` lists the SHA-256 digest of each frozen mask file as a record of what was used. The digests cannot be used to check a regenerated mask, even one made from an identical table: every frozen file also masks cells in the column of the downstream target, which no imputer or metric reads, and the mask generator in this release leaves that column observed. `results/target_role_audit.json` gives the number of such cells in each file. `results/T5_stats/mask_bitcheck.json` records that, in the 15 conditions whose configuration names the target, the columns the imputers read were regenerated bit for bit.
- The build reports and the mask metadata files that the build scripts and the mask generator write under `data/`. Online Resource 1 names two of them, `mimic_build_report.json` and the per-seed `meta.json` of the real-pattern masks; they are written again when the tables are built and the masks are regenerated.
- Intermediate files of the development tree that some generators under `reporting/` and `experiments/` also read: per-run and per-seed files under `results/` that `docs/public_release_list.tsv` does not list, and two registry files of the development record. Those generators do not run from this tree alone.

## Reproducing

- Environment: `environment.lock.yml` / `requirements.lock.txt` (Python 3.10). The entry points enforce the BLAS thread settings and refuse to start unless `PYTHONHASHSEED` is set.
- Data: build the MIMIC-IV, eICU, NHANES and CDC2022 tables with `data_layer/` (MIMIC-IV and eICU need credentials), then regenerate the masks. "What is not here" says what a rebuilt table reproduces and what it does not.
- Synthetic tables: the scripts that read the synthetic tables find them through the environment variable `SNI_R0_ROOT`; set it to the `synthetic/` directory of this tree.
- Experiments: see the module docstrings under `experiments/`; every stage prints its exact invocation.

## AI-assisted workflow

The authors used Anthropic Claude to assist with code development, execution of the specified analyses, and manuscript drafting. The authors directed and reviewed all work and take full responsibility for the content of the publication. This section is a fuller account of that workflow than the paper's declaration carries.

**Scope.** Statistical rule drafting, experiment design, analysis code, artifact generation, and the machine checks described here. It did not extend to data access: the restricted tables were handled under the data use agreements by the authors.

**Measured, not estimated.** A commit counts as AI-assisted when it carries a `Co-Authored-By: Claude` trailer, written by the tooling on every such commit. Across the development history, counted on 15 December 2026: **432 of 473 commits**, by category -- artifact generation 263, experiment design 174, audit and verification 142, manuscript drafting 134, analysis code 74, text editing 66, statistical rule drafting 48, interpretation supplement 36, uncategorized 19, discussion blueprint 7. **These counts come from the private development history, not from this repository:** this is a fresh single-commit tree, so the trailers cannot be counted here. `experiments/ai_usage_inventory.py` ships and regenerates the table from a checkout that has that history.

**What the authors kept.** Every decision rule was fixed before its measurement and committed with a zero-artifact attestation. Every verdict is computed by code from a single evidence source, never typed. Where a machine check and a written claim disagreed, the claim was corrected.

**Two session names.** Comments in the code, some rule documents and some archived records refer to "Chat" and "Code". They are the two Claude sessions of this workflow: one drafted the rules, the instructions and the wording, and reviewed the results; the other ran the analyses on the analysis server. A "Chat ruling" is a decision drafted in the first session that the first author approved and passed to the second.

## License

MIT -- see [`LICENSE`](LICENSE). The MIT terms cover the SOFTWARE here. They do not grant rights to data this repository does not contain: the MIMIC-IV and eICU derived tables are restricted-access and are not distributed, and neither are trained weights or the frozen mask files. `prereg_archive/` is an evidence bundle, hash-stable by design; redistribute it unchanged or not at all.
