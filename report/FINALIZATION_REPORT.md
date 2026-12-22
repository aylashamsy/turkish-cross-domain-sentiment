# Final submission verification

**Branch** `feature/day10-finalization` at `b766c72683cd3677f1e0eabaab55e9a360f295cb`, the same tip as `ayla-dev`. Local `main` at `0461e6b` is ten commits behind and has no unique commits relative to this branch. No remote synchronization or merge was attempted. The index is empty of changes. Nothing was staged, committed or pushed.

## Official submission files

| Item | Verified version |
|---|---|
| [Final academic report](final_report/final_report.pdf) | 12 IEEEtran pages, 18 tables, 13 figures, 16 equations and 15 references. The approved PDF and [LaTeX](final_report/main.tex) already had the correct D19 interval. Neither was rebuilt. |
| [Final presentation](https://github.com/aylashamsy/turkish-cross-domain-sentiment/blob/87ac1f377dc69e155e16205fb437ebc7c6692f29/report/presentation/final_presentation_enhanced.pptx) | 30 editable slides with native animations. Use Slide Show mode for the activity. |
| [Static presentation PDF](https://github.com/aylashamsy/turkish-cross-domain-sentiment/blob/87ac1f377dc69e155e16205fb437ebc7c6692f29/report/presentation/final_presentation_enhanced.pdf) | 30 pages exported by PowerPoint from the corrected deck. Reveals are already visible. |
| [Speaker notes](https://github.com/aylashamsy/turkish-cross-domain-sentiment/blob/87ac1f377dc69e155e16205fb437ebc7c6692f29/report/presentation/speaker_notes.md) and [instructor Q&A](presentation/instructor_qa.md) | 30 note sections aligned with the deck and 30 instructor questions. |
| [README](../README.md) and [experiment summary](final_report/experiment_summary.md) | Official links, evidence, setup, execution order and reproducibility limits. |

The [report review](final_report/REPORT_ENHANCEMENT_SUMMARY.md) and [presentation review](presentation/PRESENTATION_ENHANCEMENT_REPORT.md) record the previous layout, source and playback checks. The author names and affiliation are unchanged. Original and superseded files stay local, outside the submission.

## D19 resolution

The [paired comparison CSV](../results/comprehensive_analysis/tables/agreement_mcnemar_bootstrap_holm.csv) defines D19 as Hotel → Movie, 1% target training, seed 42, full fine-tuning minus matched scratch, 5,323 test reviews. The CSV gives `difference_pp = 7.020156832698143`, `lower_pp = 5.546675575550583` and `upper_pp = 8.514291496833316`. Rounding once to two decimals gives **+7.02 pp, individual 95% bootstrap CI [5.55, 8.51] pp**. The previously reported upper endpoint in the presentation was a transcription discrepancy. The Holm-adjusted McNemar p-value refers to paired correctness and is a separate field.

- Confirmed the source and compiled report on page 10, Table XV. Corrected slide 24, the matching PDF page and the experiment summary. Added the verified interval to the README and both versions of the notes. Checked each final file for the correct endpoints.
- The gain averaged over three training seeds remains **+4.83 pp**. In the reverse direction D06 gives +24.05 pp with a 95% interval of [21.14, 27.03] pp, versus the three-seed mean +25.32 pp. Each individual interval uses 5,000 label-stratified paired resamples, conditional on fitted models and without multiplicity adjustment. No resampling was rerun.
- The presentation passed package, layout and reimport checks. Only the XML for slide 24 and its notes changed among the existing package parts. PowerPoint opened the file and counted 130 effects, 48 click groups and 20 animated slides. All 30 note bodies matched the Markdown after formatting normalization. Rendering and comparing all 30 PDF pages showed a change only at the corrected digits on page 24. The previous playback test covered all clicks. This check did not repeat the live rehearsal or test classroom equipment.

## Scientific consistency

- Verified six partition sizes, label totals and 15 exact overlap checks. The raw 65,000 reviews yielded 64,383 unique IDs and cleaned texts after 27 conflict, 15 cross-domain and 575 duplicate removals. Exact checks cannot rule out paraphrases.
- Rechecked 12 direct comparisons and all seven reported metrics per row, all 28 target means and sample SDs, and all 36 matched subset fingerprints. Tuned LR led numerically across four direct pairings. Tuned LSTM transfer gaps were 4.45 and 24.80 pp. Hotel parameters fell from 6,449,473 to 1,932,449 (70.04%).
- Verified the experiment inventory of 66 LR search records, two initial LSTM sources, 74 tuning trials, 100 target trials, 84 selected runs, 168 adaptation evaluations and 180 total evaluation rows. Of 26 paired accuracy comparisons, 10 passed Holm adjustment at 0.05. The other 16 do not prove equivalence.
- In Movie → Hotel and Hotel → Movie order, 10% full updates gained 6.34 and 11.87 pp over zero-shot, and +0.82 and −0.26 pp over scratch. Source retention was 98.40% and 98.39%. Checked OOV rates of 25.26% and 34.19%, review-level associations, Brier scores, ECE and fitting times against the stored tables. Times exclude the search and depend on the runtime and availability of the source fit.
- Reconstructed the seed-42 matrices from existing predictions. Hotel errors fell from 161 to 80 (99 fixed, 18 new, 62 persistent). Movie errors fell from 1,587 to 948 (830 fixed, 191 new, 757 persistent).
- Both qualitative CSVs agree on all primary category counts. The selected 60 reviews received preliminary AI-assisted annotations. The researcher separately confirmed six **possible label ambiguities**. The other 54 lack systematic human verification. The annotation file retains draft status. No label changed. No independent second reviewer or agreement measurement was available. The frequencies describe the sampled transitions only.

## Environment and regression checks

The Windows environment check passed on Python 3.11.0, TensorFlow 2.20.0, Keras 3.16.0, NumPy 2.4.6, pandas 3.1.2 and scikit-learn 1.9.1, with CPU available. JupyterLab reported 4.6.7. The installed environment matched all 151 lockfile entries and 13 direct requirements. An offline pip dry run against the lock succeeded. Both the main environment and the separate pandas 2.2.3 recovery environment passed `pip check`. No clean installation or dependency upgrade was performed.

The README now uses an explicit Python 3.11 path because the default Windows launcher found only 3.14 here. Checked notebook names, source settings, branch and commit guards, Drive inputs and output locations against the repository. Notebook 00 is optional. Run order is 01–02 for exploration and preparation, 03–05 for direct models, 06 for tuning, 07 for adaptation, and 08–09 for analysis. Notebook 04 requires a Colab GPU and a configured repository owner. Notebook 07's smoke mode invokes training tests even with a zero production budget. Use preflight for verification. No notebook was rerun.

**49 of 49 eligible tests passed** with zero errors, failures or skips. Unittest discovery found 52 tests. An in-memory filter excluded the three below before execution, with logistic regression and Keras fitting blocked. Synthetic feature transformations and simulated fits ran. No tests were edited.

- `test_training_and_cross_domain_evaluation`
- `test_real_smoke`
- `test_reverse_and_diagnostics`

Keras emitted mask-propagation warnings during synthetic adaptation checks. The warnings did not fail assertions. No training run investigated them. The standalone `tests/verify_research.py` also fits a classifier and was omitted.

## File integrity and privacy

All 1,233 local files under `results/` matched their pre-check SHA-256 snapshot, including the eight ignored LR recovery files. Git showed no changes in results, data, notebooks, source, tests or configurations. The following independent checks compare manifest entries. Line endings were normalized only in memory. Some checks cover overlapping sets of files.

| Artifact group | Raw byte matches | Additional CRLF to LF matches | Unresolved |
|---|---:|---:|---:|
| [Comprehensive analysis](../results/comprehensive_analysis/metadata/checksums.json) | 18 | 31 | 0 |
| Adaptation completion maps | 0 | 348 | 0 |
| Adaptation histories | 0 | 100 | 0 |
| Tuning histories | 0 | 74 | 0 |
| Tuning test tables and confusion plots | 2 | 2 | 0 |
| Total | 20 | 555 | 0 |

| Artifact | SHA-256 |
|---|---|
| Official report | `CF9B6D5B3CB5FD583336CB2A234D578DD99728CC75D241047302589F5E1C1258` |
| Official PowerPoint | `4D69D72C420EAFAD0203708DD0B26F78EFCCC1B9908218397A043C5963290116` |
| Slide PDF | `DE389EEEBFFEE012F0CB389E6DF2D7857D69374C182822BD6CBC0D3906B88401` |
| Original progress PDF, preserved locally | `B935E64FFC41DB3232534CE2FEAEEBF3490CD788AF28245E37527AC49A35FA7C` |

The ignore rules protect local reviews, private annotations, recovered LR bundles, common credential files, checkpoints, compilation files, rendering directories, the original progress report, backups and superseded slides. Checked the submission file list and local links against the files available to Git. Text scans for credential patterns and 25-character review prefixes found no matches in the submission. Such scans cannot guarantee the absence of every possible secret or short fragment.

## Remaining limitations

Two unequal domains, different capacities and vocabulary sizes, fixed source token mappings and three adaptation seeds constrain generalization. Every training fraction used the full labeled target validation set. Scratch and transfer could use different learning rates and stopping epochs. The statistics are exploratory and post hoc on previously viewed test sets. No equal-size source control or additional domain was tested.

The local lock does not reproduce the Colab runtime. Full replay needs external partitions and matching model files. The earlier LR recovery matched aggregate classification results with pandas 2.2.3. With pandas 3.1.2, differences up to 1.11 × 10⁻¹⁶ affected the strict comparison. Historical LR and initial LSTM hashes are missing, so original prediction identity remains uncertain. No training, experiment or independent annotation was performed in this check. The [report review](final_report/REPORT_ENHANCEMENT_SUMMARY.md) records the outstanding publisher check for Monemi Rad et al., reference [2]. Unverified accuracy figures remain omitted.

## Git state and recommended staging

`git diff --check` passed. The staging dry run selected the two modified files and 18 new files below. The progress PDF and old editions remain on disk and ignored. The following is the full working-tree status before staging.

```text
## feature/day10-finalization
 M .gitignore
 M README.md
?? report/FINALIZATION_REPORT.md
?? report/final_report/REPORT_ENHANCEMENT_SUMMARY.md
?? report/final_report/experiment_summary.md
?? report/final_report/figures/architecture.tex
?? report/final_report/figures/categories.tex
?? report/final_report/figures/initialization.tex
?? report/final_report/figures/layers.tex
?? report/final_report/figures/lexical.tex
?? report/final_report/figures/preprocessing.tex
?? report/final_report/figures/workflow.tex
?? report/final_report/final_report.pdf
?? report/final_report/main.tex
?? report/final_report/references.bib
?? report/presentation/PRESENTATION_ENHANCEMENT_REPORT.md
?? report/presentation/final_presentation_enhanced.pdf
?? report/presentation/final_presentation_enhanced.pptx
?? report/presentation/instructor_qa.md
?? report/presentation/speaker_notes.md
```

Review the dry run again if files have changed. Only the dry run and read-only checks were performed. The actual staging command is for the reviewer.

```powershell
git status -sb -uall
git add --dry-run -- .gitignore README.md report/
git add -- .gitignore README.md report/
git diff --cached --stat
git diff --cached --check
```
