# Academic report revision and verification

[Read the 12-page paper](final_report.pdf) · [Editable LaTeX](main.tex) · [Bibliography](references.bib) · [Evidence guide](experiment_summary.md) · [Vector figures](figures/)

## Scope

The five-page conference paper was expanded to **12 pages** in the same IEEEtran conference format. The title, authors, affiliation and eight research questions are preserved. The original PDF, LaTeX and bibliography were backed up locally before revision and are excluded from the submission. The untracked progress report in the parent directory remains unchanged. No instructor page cap was found in the supplied materials.

| Item | Before | After |
|---|---:|---:|
| Pages | 5 | 12 |
| Numbered tables | 5 | 18 |
| Numbered figures | 3 | 13 |
| Bibliography entries | 5 | 15 |

The enhanced paper contains nine numbered sections and 16 numbered equations. No new training, model selection, statistical resampling or experimental run was performed. Verification used the existing code, notebook outputs, trial metadata, tables and prediction files. The research implementation, dataset labels, result files and manifests were left intact.

## Changes by section

| Paper section | Changes and evidence |
|---|---|
| Abstract and I | Preserved the bidirectional gaps, strongest low-data gains and RQ1–RQ8. Explained Turkish inflection, lexical baselines and why target supervision requires a matched control. |
| II | Restored individual discussions and a four-study comparison in Table I. Distinguished testing across collections from evaluating the same fitted classifier in a new domain. |
| III | Separated raw word counts, class balance and vocabulary types from cleaned duplicates, ordered exclusions and label-stratified partitions. Figure 1 and Tables II–III document the data. |
| IV | Added workflow, preprocessing, TF-IDF/LR, network, layer-freezing and initialization diagrams in Figs. 2–7. Tables IV–VII cover LR settings, source search, actual LSTM settings and trainable weights. Equations 1–9 cover the fitted representations and classifiers. |
| V | Separated fits, reused trials, predictions and evaluations in Table VIII. Equations 10–16 define scores, contrasts, calibration and paired correctness. |
| VI | Tables IX–XII give direct metrics, the original six-decimal comparison, 10% strategies and the six training fractions with SDs. Figs. 8–10 show gaps, learning curves and retention. Tables XIII–XVIII cover gains, probability diagnostics, paired results, associations, confusion matrices with transitions, and timing. Figs. 11–13 cover OOV, reliability and qualitative categories. |
| VII–IX | Organized interpretation around the eight questions. Added conditional model choices, concrete follow-up studies, software and external artifact requirements, and an explicit answer to each question. |

Six new method diagrams use editable TikZ. The seventh vector file redraws the [original qualitative plot](../../results/qualitative_analysis/qualitative_category_distribution.png) with the same ten primary counts at column-readable size. Existing EDA and evaluation images are linked directly from the results tree. The [evidence guide](experiment_summary.md) links secondary plots, metrics, ID-level transition records without review text and the full paired table.

## Scientific and numerical checks

- **Dataset.** The local raw file has 65,000 records with six populated fields. Sequential removals of 0, 27, 15 and 575 leave 64,383. Checked the six partition counts and positive totals against the saved data. All retained IDs and cleaned texts were unique. All 15 pairwise partitions passed exact overlap checks. These checks cannot exclude near duplicates.
- **Selection.** Verified 66 LR search entries, two initial LSTM sources, 74 distinct tuning records and 100 target trial histories. Reused trials explain why adding stage rows overcounts. The selected 84 target runs yielded 168 evaluations, and 12 direct evaluations gave 180 rows. Initial LR comparisons are validation only. Hotel dropout changed from 0.3 after the single-seed search to 0.5 after ranking the three finalists across seeds.
- **Representation and scoring.** The LSTM decision rule uses a strict probability greater than 0.5. LR recovery verified model predictions against that rule. Reported input lengths are 128 and 512. The preparatory 256-token setting was not used for these fits. The parameter count fell from 6,449,473 to 1,932,449 on hotels, a 70.04% reduction. Vocabulary caps include two reserved indices when reached.
- **Test scores.** Matched all seven reported metrics in each of 12 direct rows and the separate six-decimal macro F1 values. Recomputed all 28 three-seed target means and sample SDs from evaluation rows. All 36 full and scratch direction/ratio/seed pairs have the same subset fingerprints. The 1% condition adds 1,116 hotel or 5,322 movie validation labels to 89 or 426 training examples. Training fractions therefore describe only the fitting subset.
- **Interpretation.** Matched scratch retains source token IDs, and full fine-tuning updates embedding weights. Independently optimized target-only training has its own vocabulary. Selected rates and stopping times can differ between FT and scratch. The 10% gains over zero-shot (+6.34 and +11.87 pp) differ from gains over scratch (+0.82 and −0.26 pp). Timing with a selected source fit excludes search. Efficiency thresholds reference each direction’s full fine-tuning mean at 100%.
- **Inference.** All 26 archived comparisons have 5,000 paired bootstrap replicates. Ten accuracy differences passed Holm adjustment. The other 16 do not establish equivalence. The individual macro F1 intervals do not adjust for multiple comparisons or retraining. The seed-42 1% gains of 24.05 and 7.02 pp differ from the three-seed means of 25.32 and 4.83 pp.
- **Error reconstruction.** Rejoined saved seed-42 predictions by ID to verify four confusion matrices. On hotels 99 fixed, 18 new and 62 persistent errors took the total from 161 to 80 (50.31% reduction). On movies 830 fixed, 191 new and 757 persistent errors took the total from 1,587 to 948 (40.26%). These are complete test counts.
- **Qualitative review.** The two final CSVs agree on all primary counts by direction and transition. The sample comprises 60 unique direction/ID pairs, ten per transition per direction. It contains 18 mixed cases and six possible label ambiguities. The AI-assisted draft status is preserved. The separate researcher confirmation of those six comes from the project brief. The other 54 lack systematic human verification. No original label was changed. All illustrative text was composed for the paper.

## Reference audit

Three of the four earlier research papers were checked against their full texts. [Çakıcı et al.](https://doi.org/10.1007/s10579-025-09869-6) support the dataset-dependent model rankings. [Ijaz et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0297028) describe five collections and transfer comparisons. [Ba Alawi and Bozkurt](https://doi.org/10.1007/s13369-024-09360-4) compare Turkish embedding methods. The [Humir distribution](https://huggingface.co/datasets/Alaettin/Humir-Sentiment-Datasets) retains the original access date.

**Researcher check for reference [2].** The [Monemi Rad article record](https://doi.org/10.22059/JITM.2023.308727.2590) and [indexed metadata](https://api.openalex.org/works/https://doi.org/10.22059/JITM.2023.308727.2590) support the title, venue, year, volume, issue and DOI. The [journal page](https://jitm.ut.ac.ir/article_96938.html) did not return an accessible full text during review. Indexes differ on authorship. The paper explicitly attributes the laptop-to-movie protocol and qualitative finding to the earlier project review. Unverified numerical claims were omitted. Confirm the author line, final page 34 and five-class representation and transfer details against the publisher copy before publication.

Ten methodological references were added. The table records the bibliographic source used for each. Conference and stable archive links are given where no venue DOI was used.

| Ref. | Role | Verification |
|---|---|---|
| 6 | Transfer learning | Pan and Yang, IEEE TKDE, 2010. [DOI record](https://doi.org/10.1109/TKDE.2009.191) |
| 7 | Term weighting | Salton and Buckley, Information Processing & Management, 1988. [Publisher record](https://doi.org/10.1016/0306-4573%2888%2990021-0). Exact smoothing and normalization also checked against [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html) and the project settings. |
| 8 | Original LSTM | Hochreiter and Schmidhuber, Neural Computation, 1997. [Indexed paper and DOI](https://pubmed.ncbi.nlm.nih.gov/9377276/) |
| 9 | Forget gate | Gers, Schmidhuber and Cummins, Neural Computation, 2000. [Indexed paper and DOI](https://pubmed.ncbi.nlm.nih.gov/11032042/) |
| 10 | Adam | Kingma and Ba, ICLR 2015. [Paper](https://arxiv.org/abs/1412.6980) and [conference record](https://dblp.org/rec/journals/corr/KingmaB14.html). The preprint dates to 2014. |
| 11 | Probability scoring | Brier, Monthly Weather Review, 1950. [Publisher record and DOI](https://journals.ametsoc.org/doi/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2). The report specifies the binary positive-probability version. |
| 12 | Calibration | Guo, Pleiss, Sun and Weinberger, ICML 2017. [PMLR proceedings](https://proceedings.mlr.press/v70/guo17a.html) |
| 13 | Paired correctness | McNemar, Psychometrika, 1947. [DOI record](https://doi.org/10.1007/BF02295996) |
| 14 | Family-wise correction | Holm, Scandinavian Journal of Statistics, 1979. [Stable article record](https://www.jstor.org/stable/4615733) |
| 15 | Bootstrap uncertainty | Efron and Tibshirani, Statistical Science, 1986. [DOI record](https://doi.org/10.1214/ss/1177013815) |

## Build and integrity checks

Tectonic compiled `main.tex` with IEEEtran, BibTeX and TeX Gyre Termes. All 15 references are cited. The final log has no missing glyphs, unresolved citations, unresolved cross-references or overfull boxes. Fontconfig reported a missing default configuration, and IEEEtran requested legacy Times shapes during initialization. The explicit font files rendered correctly. Some underfull boxes remain, including the long dataset link. I reviewed all 12 rendered pages for legibility, placement, clipped content, Turkish casing, equations, captions and table alignment. The archived raster plots have smaller labels than the native diagrams. Their originals remain available through the evidence links.

| SHA-256 checks | Exact file bytes | Matched after CRLF → LF in memory | Unresolved |
|---|---:|---:|---:|
| Comprehensive analysis | 18 | 31 | 0 |
| Adaptation artifact maps | 0 | 348 | 0 |
| Adaptation histories | 0 | 100 | 0 |
| Tuning histories | 0 | 74 | 0 |
| Tuning test tables and confusion plots | 2 | 2 | 0 |

These 575 checks refer to manifest entries and can cover overlapping file sets. No file was normalized on disk. The original report and progress PDF hashes were checked before delivery.

| PDF | SHA-256 |
|---|---|
| Progress report | `B935E64FFC41DB3232534CE2FEAEEBF3490CD788AF28245E37527AC49A35FA7C` |
| Five-page backup | `E4FA94DBD0B91341B98412B3EDBEF508A6F19B0943931349A396EED5F1E01279` |
| Enhanced report | `CF9B6D5B3CB5FD583336CB2A234D578DD99728CC75D241047302589F5E1C1258` |

## Cross-document checks

The [README](../../README.md) points to the 30-slide edition used by the speaker notes. The [Day 10 record](../FINALIZATION_REPORT.md) now distinguishes the original checks from the revised outputs. The paper keeps the four related studies at references 1–4 and the conclusion in Section IX to match the embedded and standalone notes. The final verification record documents the subsequent D19 correction to slide 24 and its notes.

I checked the local Markdown links, TeX inputs and citations. Scanning the submission text and presenter materials found no 25-character raw or cleaned review prefixes, local user paths, email addresses or common API token patterns. These are limited pattern checks.

## Remaining limits

Two unequal domains, different model capacities, fixed word mappings and three seeds limit generalization. The tests had been inspected earlier. Historical LR and initial LSTM hashes are unavailable. Recovered LR aggregates agree, while historical review-level identity remains uncertain. Runtime differences and missing external checkpoints prevent a complete replay from a clone. No new experiment was run to address these limitations. Equal-sized source controls, new domains, alternative tokenization, fixed total label budgets, fresh tests and independent double annotation with agreement measurement remain future work.

The presentation should be rehearsed on the actual classroom computer. The [presentation review](../presentation/PRESENTATION_ENHANCEMENT_REPORT.md) documents the prior PowerPoint checks. Work remains on `feature/day10-finalization` with no staging, commit, push or merge.
