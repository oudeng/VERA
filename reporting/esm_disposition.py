"""ESM fragment: the account of the prescribed analyses (P9-E6).

Reads results/R2_disposition/disposition_facts.json (written by
experiments/disposition_facts.py) and, for the closing paragraph on HyperImpute
in the downstream units only, readout R4
(results/R2_checks/R4_downstream_standin.json, written by
experiments/r2c_readouts.py); writes two:

  reporting/out/sec_esm_disposition.tex
      the body of the ESM section "Account of the prescribed analyses" (its
      \\section line is in paperY_ESM.tex): the lead, seven paragraphs and
      a closing one on HyperImpute in the downstream units, the
      table of prescribed and printed intervals (tab:m2) and the table of the
      forty prescribed analyses (tab:disposition);
  reporting/out/disposition_macros.tex
      \\dispFaithMIMICPrescribed, the prescribed interval that the main text's
      faithfulness section quotes.

The English is the approved text (instruction P9-E6, appendix A, as amended by
its rulings C2, C3, C4 and C6). Every number the instruction's appendix C lists
is a slot, <<fact id>>, filled with that fact's printed text; <<word:id>> is
the same fact's value as a word. The counts the captions and the lead state
(forty rows, three dashes, four daggers) are counted here. Nothing is written
unless every assertion in the fact file holds and the checks below agree with
the fact file: which rows carry a dagger or a dash is decided here from the
interval values and must equal the fact file's marks.

    PYTHONHASHSEED=2025 python -B reporting/esm_disposition.py [--selftest]
    python -B reporting/esm_disposition.py --facts F --out-dir D   (D not reporting/out)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from common import runconfig                                     # noqa: E402
from reporting.latex import CAPTION_GAP_PT, CAPTION_RULE_GAP, write_tex  # noqa: E402

FACTS = CODE_ROOT / "results" / "R2_disposition" / "disposition_facts.json"
R4 = CODE_ROOT / "results" / "R2_checks" / "R4_downstream_standin.json"
OUT = CODE_ROOT / "reporting" / "out"
FRAGMENT = "sec_esm_disposition.tex"
MACROS = "disposition_macros.tex"

# --------------------------------------------------------------------------
# The approved English. Slots: <<fact id>>, <<word:fact id>>, <<#count>>.
# --------------------------------------------------------------------------

LEAD = r"""The <<lead.rule_documents>> rule documents listed in the preceding section prescribe more
analyses than the paper reports. Reading them against the paper and this
document, we identified <<#rows>> prescribed analyses whose results are not
printed, or are printed only in part. This section accounts for each:
whether it was carried out, what it showed, and whether a later rule or a
recorded decision of ours replaced it. Table~\ref{tab:disposition} lists all
<<#rows>>. The paragraphs before the table cover those that bear on a statement
made in the paper; where a result given here differs from what the paper
prints for the same comparison, the difference is stated. The result files
underlying this section are in the public repository (\texttt{results/})."""

P1 = r"""\paragraph{Benchmark statistics.}
The benchmark statistics rule (\texttt{T45\_statistics\_rules}) prescribes
five analyses within each family, a family being one dataset, mechanism,
missing rate and metric: a Friedman test across the nine methods; Wilcoxon
signed-rank tests of SNI against each of the eight baselines, Holm-corrected
within the family, with a rank-biserial effect size; a seeded bootstrap
interval for the median paired difference; an equivalence test (two
one-sided tests, with a margin of half the median across-seed standard
deviation), which the rule requires before any statement that SNI matches a
baseline; and a critical-difference diagram. The first four were run on the
corrected benchmark, over <<p1.n_families>> families: <<p1.n_nrmse>> on NRMSE and <<p1.n_f1>> on Macro-F1 (in a
further <<p1.n_undefined>> families Macro-F1 is not defined for the dataset). The diagram
was not produced, and no reason was recorded.

The Friedman test gave $p<0.05$ in all <<p1.n_families>> families. No signed-rank test
reached $0.05$, with or without the Holm correction, and none could have:
with five seeds the smallest attainable two-sided $p$ is $<<p1.p_floor>>$. The
median paired difference favors SNI in <<p1.fav_sni>> of the <<p1.n_comparisons>> comparisons and the
baseline in <<p1.fav_base>>. The bootstrap interval excludes zero in <<p1.excl>> of them, on
SNI's side in <<p1.excl_sni>> and on the baseline's in <<p1.excl_base>> (NRMSE: <<p1.excl_nrmse_sni>> and <<p1.excl_nrmse_base>>;
Macro-F1: <<p1.excl_f1_sni>> and <<p1.excl_f1_base>>). These intervals resample the same five seeds and are
descriptive. For each of the eight baselines and on both metrics, the side
that the majority of the comparisons take is the side on which that baseline
stands relative to SNI in the average-rank table of the main text. In <<p1.all8_sni>>
families, all of them Macro-F1 under MNAR, the median paired difference
favors SNI against all eight baselines; in no family does it favor all eight
baselines against SNI. No comparison met the equivalence criterion (<<p1.tost_met>> of
<<p1.tost_defined>>; in <<p1.zero_margin_families>> family the margin is zero, so the test is undefined for its
<<p1.zero_margin_comparisons>> comparisons). The paper makes no statement that SNI matches any
baseline.

The implementation differs from the text of the rule in four details: the
Friedman test calls a library routine and not the project's own module; the
effect size is computed by a different function from the one the rule names;
one long-form table is written where the rule asks for several; and the
equivalence output stores the two one-sided $p$ values, not the bounds."""

P2 = r"""\paragraph{Intervals beside the seed-level tests.}
The cluster-robust rule (\texttt{T51\_statistical\_analysis\_rules})
prescribes, as the uncertainty statement beside each exact test, a
hierarchical bootstrap interval for the pooled median paired difference:
seeds are resampled with replacement, and then targets within each drawn
seed. The paper prints a different interval: one for the test statistic $T$
itself, with seeds resampled and the targets held fixed (Methods). We made
the change on <<p2.date>>, after the prescribed intervals had been computed.
The reasons recorded at the time are that the interval should refer to the
statistic that is tested, and that the targets are a fixed reference set, so
that the inference concerns training randomness only. The rule document was
not amended. The prescribed intervals are given in Table~\ref{tab:m2}
beside the printed ones. The two differ on whether zero is included in <<p2.n_differ>>
of the <<p2.n_both>> comparisons for which both exist, all <<p2.n_differ>> on MIMIC: the primary
faithfulness comparison (prescribed $<<p2.faith.prescribed>>$; printed
$<<p2.faith.printed>>$), the repeat-draw replication at $\tau = 0.8$
(prescribed $<<p2.repeat08.prescribed>>$; printed $<<p2.repeat08.printed>>$), and the
redundancy sensitivity at $\tau = 0.5$ and at $\tau = 0.6$ (prescribed
$<<p2.red05.prescribed>>$; printed $<<p2.red05.printed>>$, the same at both). In all
<<p2.n_differ>> the prescribed interval includes zero and the printed one does not.
Neither kind of interval enters a decision: the decisions rest on the exact
tests, which are the ones the rule prescribes."""

P3 = r"""\paragraph{The pilot rule.}
The pilot rule (\texttt{T25\_pilot\_decision\_rule}) is the one committed
document that maps several axes to a single outcome. Written before the
synthetic pilot was run, it decided whether positioning the attention matrix
as an audit artifact would survive comparison with the strongest post-hoc
alternatives. It set three outcomes (go, conditional go, no-go) from the
recovery difference between the attention matrix and the best of three
post-hoc readouts, from two further conditions on cost and on what each
method needs, and, independently, from the cross-seed stability of the
attention matrix. The outcome was <<p3.outcome>> on both grounds. The attention
matrix's mean recovery AUROC was $<<p3.delta>>$ below the best post-hoc readout's
(paired Wilcoxon over the <<p3.n_cells>> cells, $p = <<p3.p>>$; lower in all
<<p3.n_lower>>). A conditional go required, among other things, that the attention
matrix's pipeline cost at most half as much as the best readout's; it cost
$<<p3.ratio>>$ times as much. Independently, the median cross-seed rank correlation
of the attention matrix was $<<p3.rho>>$, below the rule's floor of $0.5$. The
paper reports the same measurements as its recovery and stability results
and uses the rule for its scoring definition. It does not use the no-go as a
verdict on the five-axis profile, for which no mapping to a single outcome
was committed. The rule also names a supporting analysis, the agreement
between the attention matrices of MIMIC and eICU on their shared variables;
it was not carried out, and no reason was recorded."""

P4 = r"""\paragraph{The device rule.}
The device rule (\texttt{T2d1\_decision\_rule}) moved SNI from the GPU queue
to the CPU queue only if three conditions held: cost, concurrency, and
agreement of the metrics across the two devices to within their
seed-to-seed spread. The first two held. The third failed: on MIMIC the CPU
and GPU values of $R^2$ differed by $<<p4.r2_diff>>$ against a tolerance of $<<p4.r2_tol>>$.
Applied as written, the rule kept SNI on the GPU. The difference was then
traced to the framework's device-specific random-number generators and not
to a defect in the implementation. On that finding we set the third
condition aside and assigned SNI to the CPU. The benchmark in the paper
therefore runs SNI on a device that the committed rule, applied as written,
did not select. What the device does to SNI's MIMIC numbers is stated in
Sect.~\ref{sec:esm-corrections}, entry 3.3."""

P5 = r"""\paragraph{Leakage recomputation under symmetric information.}
A recomputation of the leakage axis without the same-host permutation
readout's access to the withheld values was specified on <<p5.date>>. It was
started, and we stopped it <<p5.stop_date>> after <<p5.done>> of its <<p5.total>> runs, when the
measured cost extrapolated to about <<p5.days>> days. The rule records the stop and
the reasons for it, and bars any use of the <<word:p5.done>> completed runs; none of
their values is reported here or anywhere in the paper. The leakage counts
in the paper are therefore the original ones, with the asymmetry disclosed
at each place where they appear. They have not been recomputed under
symmetric information."""

P6 = r"""\paragraph{Leakage tests.}
The confirmatory-replication rule prescribes an exact McNemar test of the
attention matrix against \TAP{} on the paired detections; the paper names
the test without giving its result. In the confirmatory batch \TAP{}
detected <<p6.conf.tap_only>> injections that the attention matrix missed, and the attention
matrix <<p6.conf.d_only>> that \TAP{} missed ($p = <<p6.conf.p>>$, <<p6.conf.pairs>> pairs). Pooled over the
frozen construction the counts are <<p6.pool.tap_only>> and <<p6.pool.d_only>> ($p = <<p6.pool.p>>$, <<p6.pool.pairs>> pairs).
By proxy class in the original batch, the only discordant pairs are in the
interaction class: <<p6.class.tap_only>>, all detected by \TAP{} alone ($p = <<p6.class.p>>$). The
same rule prescribes exact binomial tails for the null detections against a
level of $0.05$. They were computed and are archived, and the paper does
not interpret them, because the detection thresholds are themselves
estimated from <<p6.calibration>> calibration runs (Methods). The Wilson intervals that the
rule prescribes for the six-run counts are in Table~\ref{tab:disposition}."""

P7 = r"""\paragraph{Downstream prediction.}
The downstream rule (\texttt{T44\_downstream\_rules}) asks for three things
that the paper does not print. The first is SNI's rank among all nine
imputers on each metric, with its paired difference from the best of them.
These were computed. The nine imputers fall into two protocol classes, and
on <<p7.date>>, after the results were known, we decided not to rank the two
classes against each other; the paper gives within-class ranks, and the
cross-class values are in the public repository. The second is a statement
of whether the pre-audit ordering persists, in which SNI had the numerically
highest AUROC, accuracy and F1 on NHANES. It does not persist: in each of
the <<p7.nhanes_cells>> classifier-and-metric cells on NHANES at least one other imputer
scores higher than SNI, and with XGBoost the highest AUROC is that of
mean/mode filling. The third is a report of the share of TabCSDI's blocks
with negative $R^2$ on each panel. It was not made when the downstream units
were first run. No reason
was recorded, and the units stored no imputation error from which it could
be made afterwards. It was made in <<p7.rerun_month>>, when the <<p7.units>> TabCSDI units
were run again because the runner had left the implementation's default
early stopping on for TabCSDI (ledger entry B87). Each unit completes two
blocks, the training block and the test block, so TabCSDI has <<p7.blocks>> blocks on
each panel. A block is counted when $R^2 < 0$ on its masked continuous
entries, which is the definition of the negative-$R^2$ column in the
average-rank table of the main text. In the rerun units, which are the ones
behind the downstream table and train TabCSDI under the benchmark's
protocol, TabCSDI falls under that definition in <<p7.rerun.A>> blocks on the MIMIC
panel and in <<p7.rerun.B>> on the NHANES panel. The superseded units, replayed
with their original settings, give <<p7.replay.A>> and <<p7.replay.B>>. The same quantity
was not recorded for the other eight imputers.
The rule also bars any statement that SNI matches or exceeds a baseline
downstream without an equivalence test from the benchmark statistics. No
such test was run on a downstream family, and the paper makes no such
statement."""

PARAGRAPHS = (LEAD, P1, P2, P3, P4, P5, P6, P7)

#: The paragraph on HyperImpute in the downstream units (instruction P9-H1, PA104). It is
#: not filled from the fact file: its numbers come from readout R4 (a copy of the P9-H0c
#: stand-in check) through hi_downstream_paragraph(), which also asserts what the
#: sentences claim. It closes the prose, after the downstream paragraph.
HI_DOWNSTREAM = r"""\paragraph{HyperImpute in the downstream units.}
The comparison with the mean/mode baseline that identifies a fallback in the
benchmark grid cannot be applied here directly, because these units impute the
training and the test block separately. Replacing HyperImpute by the wrapper's
mean/mode fill in both blocks and repeating the downstream fit gives metrics
that differ from every one of the <<hi.units>> stored units, by <<hi.lo>> to <<hi.hi>>, so no
unit fell back in both blocks. Whether a single block fell back cannot be
determined from the records: only the summed imputation time of the two blocks
is stored, and it exceeds <<hi.limit>>~s in <<hi.over>> units."""
#: HyperImpute's time limit in the benchmark grid (baselines/registry.py), the
#: threshold readout R4 counts the downstream units against
HI_LIMIT_S = 600

INTERVAL_CAPTION = (
    r"Prescribed and printed intervals for the seed-level comparisons. "
    r"Prescribed: the hierarchical bootstrap interval of the pooled median "
    r"paired difference, with seeds and then targets resampled. Printed: the "
    r"seed-only bootstrap interval of $T$ that the paper or this document "
    r"prints for the same comparison. A dash marks the <<#dash>> comparisons for "
    r"which no interval is printed; a dagger marks the <<#dagger>> in which the "
    r"prescribed interval includes zero and the printed one does not.")
INTERVAL_HEAD = ("Comparison", "Seeds", "Prescribed", "Printed")
DAGGER = r"$^{\dagger}$"
DASH = "--"
# Layout only (ruling C14): the lead and the seven paragraphs are set inside a group in
# which a code name may break after an underscore and the emergency stretch is 2em, so
# that a rule-document name in the approved prose does not run into the margin (the
# trial build found one such line, 34.7pt). Not one character of the prose changes; the
# table's first column already breaks after underscores (ruling C10).
PROSE_OPEN = r"\begingroup\renewcommand{\_}{\textunderscore\allowbreak}\emergencystretch=2em"
PROSE_CLOSE = r"\endgroup"

TABLE_CAPTION = (
    r"The <<#rows>> prescribed analyses whose results the paper does not print, "
    r"or prints only in part, grouped by rule document. Status takes one of "
    r"four values: Computed, Computed in part, Not carried out, Stopped.")
TABLE_HEAD = ("Rule document", "Prescribed analysis", "Status",
              "Outcome, or where it stands")
STATUSES = ("Computed", "Computed in part", "Not carried out", "Stopped")
#: column widths as shares of the line, in the proportions 3.0 : 4.2 : 1.7 :
#: 6.1 cm of ruling C10, scaled so that the table fits the measure
WIDTHS = (0.20, 0.28, 0.12, 0.40)

_SEE = r"See ``{}'' above."
# (internal id -- not printed, rule document, prescribed analysis, status, outcome)
ROWS = (
    ("T45-1", "T45_statistics_rules", r"Friedman test across the nine methods",
     "Computed", _SEE.format("Benchmark statistics")),
    ("T45-2", "T45_statistics_rules",
     r"Wilcoxon signed-rank tests of SNI against each baseline, Holm-corrected, "
     r"with a rank-biserial effect size",
     "Computed", _SEE.format("Benchmark statistics")),
    ("T45-3", "T45_statistics_rules",
     r"Seeded bootstrap interval for the median paired difference",
     "Computed", _SEE.format("Benchmark statistics")),
    ("T45-4", "T45_statistics_rules",
     r"Equivalence test at a noise-anchored margin",
     "Computed", _SEE.format("Benchmark statistics")),
    ("T45-5", "T45_statistics_rules", r"Critical-difference diagram",
     "Not carried out", _SEE.format("Benchmark statistics")),
    ("S01", "T25_pilot_decision_rule",
     r"Outcome of the pilot (go, conditional go or no-go), with the recovery "
     r"difference, its test and the cost ratio",
     "Computed", _SEE.format("The pilot rule")),
    ("S02", "T25_pilot_decision_rule",
     r"Independent no-go condition on the cross-seed stability of the "
     r"attention matrix",
     "Computed", _SEE.format("The pilot rule")),
    ("S03", "T25_pilot_decision_rule",
     r"Agreement between the attention matrices of MIMIC and eICU on their "
     r"shared variables",
     "Not carried out", _SEE.format("The pilot rule")),
    ("S04", "T2d1_decision_rule",
     r"The three conditions for moving SNI to the CPU queue, and the outcome",
     "Computed", _SEE.format("The device rule")),
    ("S05", "T2d1_decision_rule", r"Peak memory at twelve-way concurrency",
     "Computed",
     r"Recorded with the device-placement runs; the paper reports the peak memory "
     r"of the idle-machine probes instead."),
    ("S06", "T32_faithfulness_decision_rule",
     r"Top-5 overlap; AUROC with the ablation's top three sources as "
     r"positives; median difference and Wilcoxon test over the <<s06.pairs>> pairs",
     "Computed in part",
     r"AUROC: attention matrix <<s06.d_mimic>> (MIMIC) and <<s06.d_eicu>> (eICU), \TAP{} "
     r"<<s06.tap_mimic>> and <<s06.tap_eicu>>. Top-5 overlap was computed per cell and not "
     r"summarized. The <<s06.pairs>>-pair test is replaced by the seed-level analysis, "
     r"which was written because the <<s06.pairs>> pairs are not independent."),
    ("S07", "T42_leakage_rules",
     r"Rank of the injected proxy across proxy strengths, reported as curves",
     "Computed in part",
     r"The ranks were written out and no curve was drawn; they are tabulated "
     r"by proxy class in Sect.~\ref{sec:esm-leakage}."),
    ("S08", "T42_leakage_rules", r"Permutation null for each condition",
     "Computed",
     r"The paper reports the null detections pooled over conditions "
     r"($n = <<s08.null_n>>$ per object); the per-condition counts are archived."),
    ("S09", "T42_confirmatory_replication_rules",
     r"Wilson intervals for the confirmatory counts; null detections of the "
     r"other objects; pooled count for \TAP{}",
     "Computed",
     r"Confirmatory batch: attention matrix <<s09.d_conf.count>> $<<s09.d_conf.wilson>>$, "
     r"\TAP{} <<s09.tap_conf.count>> $<<s09.tap_conf.wilson>>$, behavioral readouts "
     r"<<s09.beh_conf.count>> $<<s09.beh_conf.wilson>>$. Pooled: \TAP{} <<s09.tap_pool.count>> "
     r"$<<s09.tap_pool.wilson>>$. Null detections in the confirmatory batch: SHAP "
     r"<<s09.null_shap>>, same-host permutation readout <<s09.null_perm_sni>>, the others "
     r"<<s09.null_others>>. The counts for the same-host permutation readout were "
     r"obtained with its access to the withheld values."),
    ("S10", "T42_confirmatory_replication_rules",
     r"Exact McNemar test of the attention matrix against \TAP{}, on six and "
     r"on nine pairs; exact binomial tails for the null detections",
     "Computed", _SEE.format("Leakage tests")),
    ("S11", "T43_noprior_decision_rule",
     r"Pair-level median difference, Wilcoxon test, effect size and interval "
     r"for the no-prior control on both axes",
     "Computed",
     r"Replaced by the seed-level analysis. The pair-level differences are "
     r"negative on both axes, as are the seed-level effects in the paper."),
    ("S12", "T43_noprior_decision_rule",
     r"Norm of the difference between the no-prior and the standard attention "
     r"matrices",
     "Not carried out", r"No reason was recorded."),
    ("S13", "T44_downstream_rules", r"TabCSDI blocks with negative $R^2$ on each panel",
     "Computed", _SEE.format("Downstream prediction")),
    ("S14", "T44_downstream_rules",
     r"SNI's rank among the nine imputers, with its median paired difference "
     r"from the best and a bootstrap interval; whether the pre-audit ordering "
     r"persists",
     "Computed", _SEE.format("Downstream prediction")),
    ("S15", "T44_downstream_rules",
     r"Equivalence test in support of any statement of parity downstream",
     "Not carried out", _SEE.format("Downstream prediction")),
    ("S16", "T4F_presentation_rule",
     r"Deviation of each retrained host's attention matrix from the pilot's "
     r"stored matrix",
     "Computed",
     r"Bitwise agreement was expected and did not hold: the largest absolute "
     r"entry difference ranges from <<s16.min>> to <<s16.max>> over the <<s16.hosts>> hosts "
     r"(median <<s16.median>>). The paper states the difference at the level of the "
     r"score (<<s16.score_level>> in mean AUROC)."),
    ("S17", "T4F_presentation_rule",
     r"Recomputation of the leakage axis without the same-host permutation "
     r"readout's access to the withheld values",
     "Stopped",
     _SEE.format("Leakage recomputation under symmetric information")),
    ("S18", "T4F_score_verdict_rule",
     r"Statistics and verdict of the cell-level score rule",
     "Computed",
     r"The rule was retired on <<s18.retired>> and its verdict is kept as audit "
     r"history only (Sect.~\ref{sec:esm-recovery})."),
    ("S19", "T51_statistical_analysis_rules",
     r"Hierarchical bootstrap interval for the pooled median paired difference",
     "Computed", _SEE.format("Intervals beside the seed-level tests")),
    ("S20", "T51_statistical_analysis_rules",
     r"Target-level medians with a count of their signs",
     "Computed",
     r"Five-seed medians are in Table~\ref{tab:esm_faith_targets}. With fifteen "
     r"seeds the median is negative for <<s20.MIMIC>> targets on MIMIC and "
     r"for <<s20.eICU>> on eICU."),
    ("S21", "T51_statistical_analysis_rules",
     r"Exact McNemar test of the attention matrix against \TAP{}, by proxy class",
     "Computed", _SEE.format("Leakage tests")),
    ("S22", "T51_statistical_analysis_rules",
     r"One-sided $p$ for each exact test",
     "Computed",
     r"The paper prints two-sided $p$ only; the one-sided values are archived."),
    ("S23", "T52_probe_triangulation_rules",
     r"Group scores by member sum, as a sensitivity column; group scores for "
     r"the MissForest readouts",
     "Not carried out", r"No reason was recorded."),
    ("S24", "T52_probe_triangulation_rules",
     r"Hierarchical bootstrap interval for the repeat-draw replication",
     "Computed", _SEE.format("Intervals beside the seed-level tests")),
    ("S25", "T52_probe_triangulation_rules",
     r"Mapping of the grouped-permutation result to a wording branch",
     "Not carried out",
     r"No branch was written to the results. The rule's addendum downgraded "
     r"the reading of this analysis, and no branch is read from it "
     r"(Sect.~\ref{sec:esm-probe2})."),
    ("S26", "T53_tap_family_rules",
     r"Level of the random replicates and absolute level of each variant",
     "Computed in part",
     r"The band of $T$ over the random replicates is in "
     r"Table~\ref{tab:esm_tapfam}; the levels were not computed, and no reason "
     r"was recorded."),
    ("S27", "T53_tap_family_rules",
     r"Number of sparse pairs set to zero in the observed-only variant",
     "Computed", r"None on either table."),
    ("S28", "T53_input_correction_rules",
     r"Superseded and corrected $T$ for each variant of the baseline family",
     "Computed",
     r"MIMIC: absolute Spearman $<<s28.MIMIC.abs_spearman>>$, mutual information "
     r"$<<s28.MIMIC.mutual_information>>$. eICU: $<<s28.eICU.abs_spearman>>$ and "
     r"$<<s28.eICU.mutual_information>>$."),
    ("S29", "T61_information_symmetry_rules",
     r"Distance between the recomputed and the archived oracle matrices",
     "Computed",
     r"Largest absolute entry difference from <<s29.min>> to <<s29.max>> over the "
     r"<<s29.cells>> cells."),
    ("S30", "T61_information_symmetry_rules",
     r"Same-host permutation readout against the strongest external readout, "
     r"per regime",
     "Computed in part",
     r"Per-regime median paired differences, obtained without the readout's "
     r"access to the withheld values: $<<s30.linear_gaussian>>$ (linear Gaussian), "
     r"$<<s30.nonlinear_mixed>>$ (nonlinear mixed), $<<s30.interaction_xor>>$ (interaction). No "
     r"per-regime test was run. The pooled comparison is in the paper."),
    ("S31", "T61_information_symmetry_rules",
     r"The same recomputation of the leakage axis, prescribed again by this rule",
     "Stopped",
     _SEE.format("Leakage recomputation under symmetric information")),
    ("U1", "T53_input_correction_rules",
     r"Re-verification of the masked coordinates; census of the code that "
     r"reads the tables; data-lineage table",
     "Computed in part",
     r"The inputs of the baseline family were verified, and <<u1.reads>> reads were "
     r"found and classified. The lineage table was not made, and no reason was "
     r"recorded."),
    ("U2", "T60_tap_lineage_audit_rules",
     r"Lineage audits A to D and their outcome",
     "Computed",
     r"First run: <<u2.first_run>>, which led to the correction reported in "
     r"Table~\ref{tab:esm_tapfam}. Re-run after the correction: pass."),
    ("U3", "T61_information_symmetry_rules",
     r"Census of information symmetry on each axis",
     "Computed",
     r"Recovery, leakage and stability are asymmetric in favor of the "
     r"same-host permutation readout; faithfulness and cost are symmetric."),
    ("U4", "T61_information_symmetry_rules",
     r"Inventory of the comparisons that involve the same-host permutation "
     r"readout",
     "Computed",
     r"<<u4.places>> places: <<u4.disclosed>> with the asymmetry disclosed, <<u4.recomputed>> "
     r"recomputed, <<u4.symmetric>> symmetric."),
)

#: facts that are not printed through a slot, and why
NOT_SLOTTED = {
    "p1.groups": "the count behind an assertion (16 groups); the text prints no count",
    "p4.nrmse_record": "recorded only (ruling C4)",
    "tab.n_dash": "checked against the dashes counted here",
    "p2.red06.prescribed": "checked equal to tau 0.5 ('the same at both')",
    "p2.red06.printed": "checked equal to tau 0.5 ('the same at both')",
    "macro.faith_mimic_prescribed": "written to the macro file",
}

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty",
         7: "seventy", 8: "eighty", 9: "ninety"}
_SLOT = re.compile(r"<<([^<>]+)>>")


def word(n) -> str:
    """A whole number below 100 as an English word."""
    if isinstance(n, bool) or int(n) != n or not 0 <= int(n) < 100:
        raise ValueError(f"no word for {n!r}")
    n = int(n)
    if n < 20:
        return _ONES[n]
    t, o = divmod(n, 10)
    return _TENS[t] + ("" if o == 0 else "-" + _ONES[o])


def interval_text(v) -> str:
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"


def includes_zero(v) -> bool:
    return v[0] <= 0.0 <= v[1]


class Refuse(RuntimeError):
    """The fact file does not support the text; nothing is written."""


def _fill(template: str, facts: dict, counts: dict, used: set) -> str:
    def sub(m):
        key = m.group(1)
        if key.startswith("#"):
            return counts[key[1:]]
        if key.startswith("word:"):
            used.add(key[5:])
            return word(facts[key[5:]]["value"])
        used.add(key)
        return facts[key]["text"]
    out = _SLOT.sub(sub, template)
    if "<<" in out or ">>" in out:
        raise Refuse(f"an unfilled slot remains: {out[:80]!r}")
    return out


def _half_up(x: float, places: str = "0.001") -> str:
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(float(x))).quantize(Decimal(places), rounding=ROUND_HALF_UP))


def hi_downstream_paragraph(r4: dict) -> str:
    """HI_DOWNSTREAM filled from readout R4, refusing unless R4 supports every clause.

    "differ from every one of the <n> stored units": R4's assertions that the
    check reproduced the archive, that the stand-in filled both blocks of every
    unit, and that no unit equals its stand-in all hold, and the smallest
    difference is above zero. The range is printed to three decimals, half up
    (a range, ruling H1-16), and must equal what R4 prints. "the summed
    imputation time ... exceeds 600 s in <k> units": R4 counts it on the stored
    time of the two blocks together and on the imputation time alone; both name
    the same units, every one above the limit.
    """
    bad = [a["id"] for a in r4["assertions"] if a.get("holds") is not True]
    if bad:
        raise Refuse(f"readout R4: assertions that do not hold: {bad}")
    need = {"validation", "both_blocks", "all_differ"} - {a["id"] for a in r4["assertions"]}
    if need:
        raise Refuse(f"readout R4 lacks the assertions the paragraph rests on: {sorted(need)}")
    f = r4["facts"]
    n = f["n_units"]["value"]
    lo, hi = f["diff_range"]["value"]
    if not 0 < lo <= hi:
        raise Refuse("readout R4: a unit equals its stand-in, or the range is not ordered")
    printed = [_half_up(lo), _half_up(hi)]
    if printed != list(f["diff_range"]["printed"]):
        raise Refuse(f"readout R4 prints {f['diff_range']['printed']}, the rounding here {printed}")
    total = f["units_over_600_s"]["value"]
    imputation = f["units_imputation_over_600_s"]["value"]
    if sorted(total) != sorted(imputation):
        raise Refuse("readout R4: the summed time and the imputation time name different units")
    if not all(v > HI_LIMIT_S for v in total.values()) or not 0 < len(total) <= n:
        raise Refuse("readout R4: a unit counted over the limit is not over it")
    fill = {"hi.units": word(n), "hi.lo": printed[0], "hi.hi": printed[1],
            "hi.limit": str(HI_LIMIT_S), "hi.over": word(len(total))}
    out = _SLOT.sub(lambda m: fill[m.group(1)], HI_DOWNSTREAM)
    if "<<" in out or ">>" in out:
        raise Refuse("an unfilled slot remains in the HyperImpute paragraph")
    return out


def slot_ids() -> set:
    """Every fact id the templates name (for the self-test and the check)."""
    texts = list(PARAGRAPHS) + [INTERVAL_CAPTION, TABLE_CAPTION]
    texts += [c for r in ROWS for c in r[2:]]
    ids = set()
    for t in texts:
        for k in _SLOT.findall(t):
            if not k.startswith("#"):
                ids.add(k[5:] if k.startswith("word:") else k)
    return ids


def _texttt(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_\allowbreak{}") + "}"


def _check(doc: dict) -> dict:
    """Everything the text asserts that is not a slot; returns the counts."""
    bad = [a["id"] for a in doc["assertions"] if a.get("holds") is not True]
    if bad:
        raise Refuse(f"assertions that do not hold: {bad}")
    facts, chain = doc["facts"], doc["rule_documents_in_chain_order"]
    if len(chain) != facts["lead.rule_documents"]["value"]:
        raise Refuse("the chain list and the lead's count of rule documents differ")
    codes = [r[0] for r in ROWS]
    if len(set(codes)) != len(codes):
        raise Refuse("a row id repeats")
    if {r[1] for r in ROWS} - set(chain):
        raise Refuse(f"a rule document not in the chain: {sorted({r[1] for r in ROWS} - set(chain))}")
    if {r[3] for r in ROWS} != set(STATUSES):
        raise Refuse("the statuses used are not the four the caption names")

    rows = doc["interval_table"]
    if [r["row"] for r in rows] != list(range(1, len(rows) + 1)):
        raise Refuse("the interval rows are not numbered 1..n in order")
    n_dash = n_dagger = n_both = 0
    for r in rows:
        if r["prescribed"] is None or interval_text(r["prescribed"]) != r["prescribed_text"]:
            raise Refuse(f"row {r['row']}: prescribed interval missing or not as printed")
        if r["printed"] is None:
            mark = "dash"
            if r.get("printed_text") is not None:
                raise Refuse(f"row {r['row']}: a printed text without a printed interval")
        else:
            n_both += 1
            if interval_text(r["printed"]) != r["printed_text"]:
                raise Refuse(f"row {r['row']}: printed interval not as printed")
            pz, qz = includes_zero(r["prescribed"]), includes_zero(r["printed"])
            if qz and not pz:
                raise Refuse(f"row {r['row']}: the printed interval includes zero and "
                             f"the prescribed one does not; the caption does not cover it")
            mark = "dagger" if (pz and not qz) else ""
        if mark != (r["mark"] or ""):
            raise Refuse(f"row {r['row']}: mark {mark!r} here, {r['mark']!r} in the fact file")
        n_dash += mark == "dash"
        n_dagger += mark == "dagger"
        if not isinstance(r["seeds"], int):
            raise Refuse(f"row {r['row']}: no seed count")
    if n_dash != facts["tab.n_dash"]["value"] or n_dagger != facts["p2.n_differ"]["value"] \
            or n_both != facts["p2.n_both"]["value"]:
        raise Refuse("the dash, dagger or both-exist counts differ from the fact file")

    by_row = {r["row"]: r for r in rows}
    pairs = {"p2.faith": 1, "p2.repeat08": 12, "p2.red05": 22, "p2.red06": 23}
    for fid, n in pairs.items():
        if facts[fid + ".prescribed"]["text"] != by_row[n]["prescribed_text"] or \
                facts[fid + ".printed"]["text"] != by_row[n]["printed_text"] or \
                by_row[n]["mark"] != "dagger":
            raise Refuse(f"{fid} is not row {n} of the interval table")
    if (facts["p2.red05.prescribed"]["text"], facts["p2.red05.printed"]["text"]) != \
            (facts["p2.red06.prescribed"]["text"], facts["p2.red06.printed"]["text"]):
        raise Refuse("tau 0.5 and 0.6 differ; 'the same at both' does not hold")
    if facts["macro.faith_mimic_prescribed"]["text"] != by_row[1]["prescribed_text"]:
        raise Refuse("the main-text interval is not row 1's prescribed interval")
    if facts["p3.n_lower"]["value"] != facts["p3.n_cells"]["value"]:
        raise Refuse("'lower in all' does not hold")

    unused = set(facts) - slot_ids() - set(NOT_SLOTTED)
    if unused:
        raise Refuse(f"facts neither slotted nor accounted for: {sorted(unused)}")
    return {"rows": word(len(ROWS)), "dash": word(n_dash), "dagger": word(n_dagger)}


def _interval_table(doc, counts, used) -> str:
    facts = doc["facts"]
    out = [r"\begin{table}[H]", r"\centering", r"\small",
           r"\caption{" + _fill(INTERVAL_CAPTION, facts, counts, used) + "}",
           r"\label{tab:m2}", CAPTION_RULE_GAP,
           r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.45\linewidth}ccc}",
           r"\toprule", " & ".join(INTERVAL_HEAD) + r" \\", r"\midrule"]
    for r in doc["interval_table"]:
        if r["mark"] == "dash":
            printed = DASH
        else:
            printed = "$" + r["printed_text"] + "$" + (DAGGER if r["mark"] == "dagger" else "")
        cells = [r["comparison"], str(r["seeds"]), "$" + r["prescribed_text"] + "$", printed]
        # no space before the row end: write_tex sets a free-standing " -- "
        # as an em dash, and the dash in this column is "--" (ruling C10)
        out.append(" & ".join(cells) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def _disposition_table(doc, counts, used) -> str:
    facts, chain = doc["facts"], doc["rule_documents_in_chain_order"]
    order = sorted(range(len(ROWS)), key=lambda i: (chain.index(ROWS[i][1]), i))
    colfmt = "".join(
        r">{\raggedright\arraybackslash}p{\dimexpr" + f"{w:.2f}" + r"\linewidth-2\tabcolsep\relax}"
        for w in WIDTHS)
    head = " & ".join(TABLE_HEAD) + r" \\"
    n = len(TABLE_HEAD)
    out = [r"\begingroup", r"\setlength{\LTcapwidth}{\textwidth}", r"\scriptsize",
           r"\begin{longtable}{" + colfmt + "}",
           r"\caption{" + _fill(TABLE_CAPTION, facts, counts, used) + "}",
           r"\label{tab:disposition}\\[" + f"{CAPTION_GAP_PT}" + "pt]",
           r"\toprule", head, r"\midrule", r"\endfirsthead",
           r"\multicolumn{" + f"{n}" + r"}{l}{Table \thetable{} (continued)}\\["
           + f"{CAPTION_GAP_PT - 2}" + "pt]",
           r"\toprule", head, r"\midrule", r"\endhead",
           r"\midrule", r"\multicolumn{" + f"{n}" + r"}{r}{continued on the next page}\\",
           r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    previous = None
    for i in order:
        _code, rule, analysis, status, outcome = ROWS[i]
        first = _texttt(rule) if rule != previous else ""
        previous = rule
        out.append(" & ".join([first, _fill(analysis, facts, counts, used), status,
                               _fill(outcome, facts, counts, used)]) + r" \\")
    out += [r"\end{longtable}", r"\endgroup"]
    return "\n".join(out)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(CODE_ROOT))
    except ValueError:
        return str(Path(p).resolve())


def build(facts_path: Path = FACTS, out_dir: Path = OUT, r4_path: Path = R4) -> tuple:
    doc = json.loads(Path(facts_path).read_text())
    counts = _check(doc)
    hi_par = hi_downstream_paragraph(json.loads(Path(r4_path).read_text()))
    facts, used = doc["facts"], set()
    prose = "\n\n".join([_fill(p, facts, counts, used) for p in PARAGRAPHS] + [hi_par])
    body = (PROSE_OPEN + "\n" + prose + "\n\n" + PROSE_CLOSE + "\n"
            + _interval_table(doc, counts, used) + "\n\n"
            + _disposition_table(doc, counts, used) + "\n")
    if used != slot_ids():
        raise Refuse(f"slots not filled: {sorted(slot_ids() - used)}")
    # Staged through write_tex in a temporary directory, so that its checks run
    # and so that nothing reaches out_dir unless the text came through unchanged:
    # write_tex rewrites some shapes (a spaced "--", a bare negative decimal),
    # and the approved text must not be rewritten.
    with tempfile.TemporaryDirectory() as td:
        staged = write_tex(Path(td) / FRAGMENT, body, provenance={
            "generator": "reporting/esm_disposition.py",
            "input": _rel(facts_path),
            "input (HyperImpute in the downstream units)": _rel(r4_path),
            "facts written at code_SNI commit": doc["generator"]["code_commit"],
            "code_SNI commit": runconfig.git_commit()}).read_text()
    if not staged.endswith("\n" + body):
        raise Refuse("write_tex changed the text; nothing written")
    n_dash = sum(r["mark"] == "dash" for r in doc["interval_table"])
    if staged.count(" & " + DASH + r"\\") != n_dash or "---" in staged:
        raise Refuse("the dash column did not survive as '--'; nothing written")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frag = out_dir / FRAGMENT
    frag.write_text(staged)
    macros = out_dir / MACROS
    macros.write_text(
        f"% generated by reporting/esm_disposition.py from {_rel(facts_path)}\n"
        r"\newcommand{\dispFaithMIMICPrescribed}{"
        + facts["macro.faith_mimic_prescribed"]["text"] + "}\n")
    return frag, macros


def _synthetic() -> dict:
    """A small, self-consistent fact file for the self-test."""
    facts = {k: {"value": 7, "text": "Q" + k.replace(".", "q").replace("_", "u")}
             for k in slot_ids() | set(NOT_SLOTTED)}
    rows = []
    for i in range(1, 27):
        pre, pri, mark = [-0.2, -0.1], [-0.15, -0.12], ""
        if i in (5, 6, 7):
            pri, mark = None, "dash"
        if i in (1, 12, 22, 23):
            pre, mark = [-0.066, 0.004], "dagger"
        rows.append({"row": i, "comparison": f"Row {i}", "seeds": 15, "prescribed": pre,
                     "prescribed_text": interval_text(pre), "printed": pri,
                     "printed_text": None if pri is None else interval_text(pri),
                     "mark": mark})
    for fid, n in {"p2.faith": 1, "p2.repeat08": 12, "p2.red05": 22, "p2.red06": 23}.items():
        facts[fid + ".prescribed"]["text"] = rows[n - 1]["prescribed_text"]
        facts[fid + ".printed"]["text"] = rows[n - 1]["printed_text"]
    facts["macro.faith_mimic_prescribed"]["text"] = rows[0]["prescribed_text"]
    facts["tab.n_dash"]["value"], facts["p2.n_differ"]["value"] = 3, 4
    facts["p2.n_both"]["value"] = 23
    facts["p3.n_lower"]["value"] = facts["p3.n_cells"]["value"] = 15
    facts["p5.done"]["value"] = 5
    facts["lead.rule_documents"]["value"] = 19
    chain = ["T25_pilot_decision_rule", "T2d1_decision_rule", "T32_faithfulness_decision_rule",
             "T32_R1_redundancy_precheck", "T42_leakage_rules",
             "T42_confirmatory_replication_rules", "T43_noprior_decision_rule",
             "T43_interpretation_supplement", "T44_downstream_rules", "T45_statistics_rules",
             "T4F_presentation_rule", "T4F_score_verdict_rule", "T51_statistical_analysis_rules",
             "T52_probe_triangulation_rules", "D51_branch_blueprints", "T53_tap_family_rules",
             "T53_input_correction_rules", "T60_tap_lineage_audit_rules",
             "T61_information_symmetry_rules"]
    return {"facts": facts, "assertions": [{"id": "a", "holds": True}],
            "interval_table": rows, "rule_documents_in_chain_order": chain,
            "generator": {"code_commit": "selftest"}}


def _synthetic_r4() -> dict:
    """A readout R4 of the shape experiments/r2c_readouts.py writes, for the self-test."""
    return {"assertions": [{"id": k, "holds": True}
                           for k in ("validation", "both_blocks", "all_differ")],
            "facts": {"n_units": {"value": 10},
                      "diff_range": {"value": [0.0224, 0.0608], "printed": ["0.022", "0.061"]},
                      "units_over_600_s": {"value": {"u1": 1099.4, "u5": 871.4}},
                      "units_imputation_over_600_s": {"value": ["u1", "u5"]}}}


def _selftest() -> int:
    import copy
    import tempfile
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("[PASS] " if cond else "[FAIL] ") + msg)
        ok = ok and bool(cond)

    def refused(doc, td, name, r4=None):
        p = Path(td) / f"{name}.json"
        p.write_text(json.dumps(doc))
        r4p = Path(td) / f"{name}_r4.json"
        r4p.write_text(json.dumps(r4 if r4 is not None else _synthetic_r4()))
        d = Path(td) / name
        try:
            build(p, d, r4p)
        except Refuse:
            return not (d / FRAGMENT).exists() and not (d / MACROS).exists()
        return False

    base = _synthetic()
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "facts.json"
        fp.write_text(json.dumps(base))
        r4p = Path(td) / "r4.json"
        r4p.write_text(json.dumps(_synthetic_r4()))
        frag, mac = build(fp, Path(td) / "ok", r4p)
        txt = frag.read_text()
        flat = " ".join(txt.split())
        check(flat.count(r"\paragraph{HyperImpute in the downstream units.}") == 1
              and "differ from every one of the ten stored units, by 0.022 to 0.061, so no "
                  "unit fell back in both blocks." in flat
              and "it exceeds 600~s in two units." in flat,
              "HyperImpute paragraph: ten units, the range half up, two units over 600 s")
        i_hi = txt.index(r"\paragraph{HyperImpute in the downstream units.}")
        check(txt.index(r"\paragraph{Downstream prediction.}") < txt.index("such\nstatement.")
              < i_hi < txt.index(PROSE_CLOSE),
              "HyperImpute paragraph after the downstream paragraph, inside the layout group")
        check("The third is a report of the share of TabCSDI's blocks with negative $R^2$ "
              "on each panel." in flat
              and "A block is counted when $R^2 < 0$ on its masked continuous entries, which "
                  "is the definition of the negative-$R^2$ column in the average-rank table "
                  "of the main text." in flat
              and "TabCSDI blocks with negative $R^2$ on each panel & Computed" in flat
              and "diverge" not in flat and "divergence" not in flat,
              "the downstream paragraph and row S13 name the negative-R2 share")
        check("<<" not in txt and ">>" not in txt, "every slot filled")
        check(txt.count("identified forty prescribed") == 1 and "The forty prescribed" in txt
              and "lists all\nforty." in txt, "forty counted from the rows, three times")
        check("A dash marks the three comparisons" in txt and "a dagger marks the four in"
              in txt, "three dashes and four daggers counted")
        check(txt.count(DAGGER) == 4 and txt.count(" & --\\\\") == 3 and "---" not in txt,
              "four daggers; three dashes survive write_tex as '--'")
        check("bars any use of the five completed runs" in txt, "word slot: five")
        check(txt.count(r"\texttt{T45\_\allowbreak{}statistics\_\allowbreak{}rules}") == 1
              and txt.count(r"\texttt{T45\_statistics\_rules}") == 1,
              "a rule document is named once in the table, once in the prose")
        body = txt.split(r"\endlastfoot", 1)[1]
        first = [ln.split(" & ")[0] for ln in body.splitlines() if ln.endswith(r" \\")]
        check(len(first) == 40 and first[0].startswith(r"\texttt{T25") and
              first[-1] == "", "40 rows, ordered by the evidence chain")
        check(mac.read_text().strip().endswith(r"{[-0.066, +0.004]}"),
              "macro carries row 1's prescribed interval")
        # the total table has its own \begingroup ... \endgroup around the longtable
        lines = txt.splitlines()
        i_open = [k for k, ln in enumerate(lines) if ln == PROSE_OPEN]
        i_close = [k for k, ln in enumerate(lines) if ln == PROSE_CLOSE]
        i_m2 = [k for k, ln in enumerate(lines) if ln == r"\begin{table}[H]"]
        i_lt = [k for k, ln in enumerate(lines) if ln.startswith(r"\begin{longtable}")]
        check(len(i_open) == 1 and len(i_close) == 2 and len(i_m2) == 1 and len(i_lt) == 1
              and lines[i_open[0] + 1].startswith("The ")
              and lines[i_close[0] - 1] == "" and i_close[0] + 1 == i_m2[0]
              and i_open[0] < i_close[0] < i_m2[0] < i_lt[0] < i_close[1],
              "layout group (ruling C14) opens before the lead, closes before the interval table")
        bad = copy.deepcopy(base)
        bad["assertions"][0]["holds"] = False
        check(refused(bad, td, "assert"), "a failed assertion: nothing written")
        bad = copy.deepcopy(base)
        bad["interval_table"][1]["mark"] = "dagger"
        check(refused(bad, td, "mark"), "a mark the values do not support: nothing written")
        bad = copy.deepcopy(base)
        bad["interval_table"][1]["printed"] = [-0.1, 0.1]
        bad["interval_table"][1]["printed_text"] = interval_text([-0.1, 0.1])
        check(refused(bad, td, "reverse"), "printed includes zero, prescribed not: refused")
        bad = copy.deepcopy(base)
        del bad["facts"]["p3.rho"]
        try:
            refused(bad, td, "missing")
            check(False, "a missing fact: refused")
        except KeyError:
            check(not (Path(td) / "missing" / FRAGMENT).exists(), "a missing fact: refused")
        bad = copy.deepcopy(base)
        bad["facts"]["p9.extra"] = {"value": 1, "text": "1"}
        check(refused(bad, td, "extra"), "a fact neither slotted nor accounted for: refused")
        r4 = _synthetic_r4()
        r4["assertions"][2]["holds"] = False
        check(refused(base, td, "r4assert", r4), "R4: a failed assertion: nothing written")
        r4 = _synthetic_r4()
        r4["facts"]["diff_range"]["value"][0] = 0.0
        check(refused(base, td, "r4equal", r4), "R4: a unit equal to its stand-in: refused")
        r4 = _synthetic_r4()
        r4["facts"]["diff_range"]["printed"] = ["0.02", "0.061"]
        check(refused(base, td, "r4print", r4), "R4: a range printed otherwise: refused")
        r4 = _synthetic_r4()
        r4["facts"]["units_imputation_over_600_s"]["value"] = ["u1"]
        check(refused(base, td, "r4units", r4),
              "R4: the two time measures name different units: refused")
        r4 = _synthetic_r4()
        r4["facts"]["units_over_600_s"]["value"]["u5"] = 599.9
        check(refused(base, td, "r4limit", r4), "R4: a unit not over the limit: refused")
    print("[SELFTEST " + ("PASS]" if ok else "FAIL]"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--facts", type=Path, default=FACTS)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if a.out_dir.resolve() == OUT.resolve() and a.facts.resolve() != FACTS.resolve():
        print("[REFUSE] a fact file other than the official one may not be "
              "written to reporting/out", file=sys.stderr)
        return 2
    try:
        frag, macros = build(a.facts, a.out_dir)
    except Refuse as e:
        print(f"[REFUSE] {e}", file=sys.stderr)
        return 1
    print(f"[OK] wrote {frag} and {macros}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
