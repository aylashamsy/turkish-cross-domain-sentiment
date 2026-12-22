# Classroom presentation review (17-slide version)

[Current PowerPoint (29 slides)](final_presentation.pptx) · [Current PDF](final_presentation.pdf) · [Turkish script](speaker_notes.md) · [Slide preview](slide_preview.png)

The original 30-slide talk was planned for 22 minutes and required 48 separate reveals. The classroom version has 17 slides with manual advance and no within-slide clicks. The audience sees English slides with Turkish examples. The presenters have Turkish scripts, cues and sources in both PowerPoint and Markdown.

## What changed after visual inspection

The most report-like pages were **4–5, 8, 11–13, 22–29** in the original. Multiple text columns competed with captions and a separate bold conclusion. Several research plots relied on labels too small to read comfortably at classroom distance. The revisions below refer to the original numbering in the first column.

| Original | Assessment and correction | Final |
|---|---|---|
| 1–5 | The cover illustration connected the two domains well. The opening then asked too many questions before explaining the task. Two contrasting uses of “sessiz” now establish one question about binary sentiment. The literature discussion stays in the paper. | 1–2 |
| 6–9 | A small histogram and a six-box preprocessing chain distracted from the unequal training sizes. One table now distinguishes raw reviews from retained partitions. Tokenization appears with the embedding example. | 3, 7 |
| 10, 16 | The two-row workflow made the audience infer how direct transfer and adaptation related. Two branches now start at the same source and meet at the same target test set. The notes identify the validation set on each path. | 4 |
| 11 | The diagram named TF-IDF and logistic regression without showing either calculation. Four invented reviews explain document frequency. The next slide carries the normalized weights through coefficients, intercept, sigmoid and decision threshold. | 5–6 |
| 12–13 | The recurrent model appeared as a single box. A token lookup now precedes three time steps of the same cell. The final word negates the phrase. The diagrams distinguish the embedding, hidden state and cell memory. Model sizes refer to the tuned models. | 7–8, 10 |
| 14–15 | Six decimal places and a small three-series plot made the audience search for the two relevant losses. The revised table rounds direct scores to four decimals. The chart compares the tuned LSTM on a shared scale. | 9–10 |
| 17–19 | The original layer matrix was useful but depended on a legend. Cells now spell out which layers can change. The matched comparison shows both starting points, shared training conditions and separately selected learning rates. | 11–13 |
| 20–21 | The paired research plots required reading small legends and comparing scales. One chart shows the difference between methods across six training fractions. A separate table changes the reference to the unchanged source model and shows retention. | 14–15 |
| 22–26 | Diagnostic tables, confidence curves, inference and training times would crowd out the main comparison. The selected error sample now accompanies a single mixed review. Secondary analyses remain available in the [paper](../final_report/final_report.pdf) and [instructor questions](instructor_qa.md). | 9, 16 |
| 27–30 | Three dense text pages delayed the conclusion. Relevant cautions now sit beside the evidence. The closing slide answers the opening question and invites discussion. | 9–10, 13–17 |

## Scientific checks

- The [experiment inventory](../final_report/experiment_summary.md) distinguishes direct tests at seed 42 from three-run adaptation means. The Holm-corrected significance statement concerns accuracy. The numerical rankings concern Macro F1.
- The [direct scores](../../results/comprehensive_analysis/tables/transfer_gaps.csv) give tuned LSTM losses of 4.45 and 24.80 percentage points. The chart uses unrounded inputs. Unequal source training sizes and model capacities prevent a causal interpretation.
- The [adaptation scores](../../results/comprehensive_analysis/tables/adaptation_summary.csv) and [gains](../../results/comprehensive_analysis/tables/gain_summary.csv) support the separate comparisons with matched scratch and zero-shot performance. The 1% training sets contain 89 hotel or 426 movie reviews. Model selection also used 1,116 hotel or 5,322 movie validation labels.
- The four-review TF-IDF illustration uses smoothed IDF and L2 normalization. The example coefficients, token IDs and vector entries are illustrative. The [qualitative counts](../../results/qualitative_analysis/qualitative_category_counts.csv) describe an intentionally selected, partially reviewed sample. No experiments were added.

## Rehearsal and verification

The 1,349-word script takes about **13 minutes 26 seconds** at 110 words per minute with 70 seconds of pauses. At 100–120 words per minute the estimate ranges from 12 minutes 24 seconds to 14 minutes 39 seconds. Cues, sources and closing questions are outside the word count. Aim to finish slide 4 by 2:59, slide 8 by 6:24, slide 12 by 9:30 and slide 15 by 11:52.

Slides 9 and 13 still ask the audience to compare four rows. On slide 9 read one row and point to the rightmost column. On slide 13 compare the last two rows. On slide 14 use the chart for the pattern and slide 13 for the small differences at 10%.

PowerPoint rendered all 30 original and 17 revised pages. Each revised page was inspected at 1280 × 720. The final file passed package, geometry and chart checks. A disposable PowerPoint copy retained edits to the first and last data cells in all seven tables and edits to both chart titles and sizes. Each embedded script, cue and source matches its Markdown section. The timing is a word-count estimate. Actual room contrast and speaking pace were not measured.
