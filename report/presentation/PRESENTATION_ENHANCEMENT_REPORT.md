# Presentation enhancement report

## Files and scope

The [enhanced PowerPoint](https://github.com/aylashamsy/turkish-cross-domain-sentiment/blob/87ac1f377dc69e155e16205fb437ebc7c6692f29/report/presentation/final_presentation_enhanced.pptx) expands the original 19 slides to 30 widescreen slides. The earlier deck and its byte-identical backup remain local. The [static PDF](https://github.com/aylashamsy/turkish-cross-domain-sentiment/blob/87ac1f377dc69e155e16205fb437ebc7c6692f29/report/presentation/final_presentation_enhanced.pdf) contains all answers and findings. The [speaker notes](https://github.com/aylashamsy/turkish-cross-domain-sentiment/blob/87ac1f377dc69e155e16205fb437ebc7c6692f29/report/presentation/speaker_notes.md) follow the enhanced order and include presenter cues, questions, transitions and sources. The old deck retains its original embedded notes.

The presenters are Ayla Shamsi and Taha Bugra Kucukenez, Department of Computer Engineering, Dokuz Eylul University, Izmir, Türkiye. Allow approximately 22 minutes as a rehearsal starting point. This is an estimate, not a timed delivery.

## Design and teaching changes

- The cover and closing illustration connect a film projector to illuminated hotel windows. It was generated specifically for this presentation. Navy backgrounds mark the audience activity, data comparison, workflow, transfer gap, limitations and conclusion. Turquoise identifies movie examples and amber identifies hotels. Blue marks model operations and trainable layers. Original research plots retain their own legends.
- Slides 2–3 introduce invented Turkish examples. In the quiz, mixed sentiment and sarcasm describe interpretive challenges. The experimental task still has two polarity labels.
- Slides 4–12 connect earlier studies to the questions, compare corpus sizes and lengths, and explain text cleaning, exact overlap checks, the eight-stage workflow, TF-IDF, LR and the implemented LSTM. The diagram labels and arrows are editable PowerPoint objects.
- Slides 13–19 distinguish source tuning, direct evaluation, zero-shot testing, layer freezing, matched scratch and the separately optimized target-only reference. The model tables preserve the original values and highlight the best comparable results.
- Slides 20–26 interpret the real learning curves, source retention, vocabulary coverage, calibration, paired inference, selected errors and timing. Slides 27–30 separate limitations, future studies, the conclusion and the final discussion invitation.
- The [clapperboard](https://lucide.dev/icons/clapperboard), [bed](https://lucide.dev/icons/bed-double) and [brain circuit](https://lucide.dev/icons/brain-circuit) are Lucide icons. The ISC license and attribution are included in the relevant PowerPoint and Markdown notes. These icons and the illustration are illustrative rather than experimental evidence.

## Native animation map

The deck contains **48 presenter-controlled click groups on 20 slides**, comprising 130 native entrance effects. Each group starts with On Click. Companion objects use With Previous to reveal related text together. Each Fade lasts 0.40 seconds. All slides use a smooth 0.45-second Fade transition, with manual advance and no timed slide changes. The remaining slides have no object builds. The presentation uses Fade consistently instead of mixing Morph, motion paths and flying text.

| Slide | Clicks | What appears |
|---:|---:|---|
| 2 | 1 | Audience prompt about the shared contrast word |
| 3 | 4 | Positive, negative, mixed and sarcastic readings, each with its explanation |
| 6 | 2 | Movie and hotel counts with domain descriptions |
| 8 | 3 | Cleaning and normalization, tokenization, numerical input |
| 10 | 8 | One research stage per click |
| 11 | 2 | TF-IDF weighting, then classification |
| 12 | 3 | Embedding lookup, recurrent state, dropout and sigmoid output |
| 13 | 2 | Movie tuning result, then hotel result |
| 14 | 1 | Accuracy significance qualification |
| 15 | 2 | Optimized LSTM gaps in opposite directions |
| 16 | 2 | Movie-to-hotel and hotel-to-movie paths |
| 17 | 3 | Head-only, partial and full training masks |
| 18 | 2 | Pretrained and random starting weights |
| 19 | 1 | Full versus matched scratch at 10% |
| 20 | 2 | Direction-specific gains at 1% target training |
| 21 | 2 | Target gains, source losses and retention at 10% |
| 23 | 1 | Movie calibration changes |
| 24 | 1 | Holm-adjusted rejection count |
| 29 | 5 | Four findings and the requested takeaway |
| 30 | 1 | Questions & Discussion |

## Scientific checks

The revision reused the original PowerPoint tables and speaker material and checked them against the [paper](../final_report/final_report.pdf), [experiment inventory](../final_report/experiment_summary.md), implementation, configs and [analysis tables](../../results/comprehensive_analysis/tables/).

- Verified all 12 direct Macro F1 values and the 10% strategy means. Tuned LR led all four direct comparisons numerically. Only Hotel → Movie had a Holm-significant accuracy advantage over tuned LSTM. Historical LR per-example identity remains unverifiable without Day 4 hashes.
- The optimized LSTM gaps were 4.45 and 24.80 percentage points (pp). The hotel model dropped from 6,449,473 to 1,932,449 parameters, a 70.04% reduction. The two transfer directions changed by −1.56 and +4.53 pp after source tuning.
- In Movie → Hotel and Hotel → Movie order, the 1% three-seed gains were +25.32 and +4.83 pp. The training counts were 89 and 426, with 1,116 and 5,322 additional validation labels. At 10%, retention was 98.40% and 98.39%.
- Checked the 25.26% and 34.19% test OOV rates, calibration and fitting-time comparisons. The 10 of 26 Holm rejections concern paired accuracy. The individual bootstrap intervals describe seed-42 Macro F1 differences and do not account for retraining.
- The [category table](../../results/qualitative_analysis/qualitative_category_counts.csv) describes a deterministic sample of 60, with ten corrected, ten new and ten persistent errors per direction. AI assisted preliminary annotations. The researcher confirmed six possible label ambiguities. The remaining 54 lack systematic human verification. The original labels were preserved. Counts cannot show causes or population frequencies. Independent annotation and agreement assessment remain proposals for future publication.

The [final verification](../FINALIZATION_REPORT.md) supersedes the original D19 interval on slide 24. The verified seed-42 gain was +7.02 pp with a 95% bootstrap CI of [5.55, 8.51] pp.

## Technical validation and remaining checks

1. The editable slide builder used the original PPTX as the source for tables, notes, instructor questions and references. The build passed package, layout and reimport validation. Microsoft PowerPoint 16.0 COM automation added native effects through `TimeLine.MainSequence.AddEffect`, applied slide transitions, saved the animated PPTX and exported the PDF.
2. PowerPoint reopened the saved presentation. In a windowed Slide Show, automated `View.Next()` commands exercised every build. On every slide the reported click count matched the planned count, the click index advanced from zero through each expected step, and the slide position remained correct. The quiz reported 0 → 1 → 2 → 3 → 4. A first windowed attempt ended with a COM cleanup error. The complete retry passed.
3. Inspected the final ZIP and parsed its XML and relationships. Checked the shape IDs, ordering, duration and trigger of every entrance, all transitions and the absence of timed advancement. All 30 embedded note bodies match their Markdown counterparts after whitespace and formatting normalization.
4. Reviewed rendered PowerPoint PDF pages for all 30 slides. Corrected the long strategy introduction on slide 17. The final PowerPoint text-bound check flagged no overflow. The title and closing pages are unnumbered. Slides 2–29 use native slide numbers. Most body and table text is 16–19 pt. The smallest pipeline labels are 15 pt and section labels are 13 pt. Sampled foreground/background pairs had contrast above 5:1. The six research PNGs match their repository sources byte for byte, with widths from 1,834 to 3,634 pixels.
5. Scanned the final slides, notes and package XML for common credential patterns and compared slide and note text against local review prefixes. No matching credentials or 28-character review prefixes were found. The short examples were written for this presentation. No datasets, private annotations, model files or experimental outputs were changed.
6. The test exercised PowerPoint playback programmatically. It did not assess physical remote buttons, projector contrast or the audience’s reading pace. Rehearse the quiz and eight workflow clicks on the classroom computer. PowerPoint editing view and the PDF show answers immediately, so use Slide Show mode for the activity.

Original and backup SHA-256

`D2A75A33DC1864801EB2B3080F592B0142012DF794B22A8CF5833CE0D1E2C314`

Official PPTX SHA-256 after the slide 24 and notes correction

`4D69D72C420EAFAD0203708DD0B26F78EFCCC1B9908218397A043C5963290116`

Work remained on `feature/day10-finalization`. No model training, staging, commit, push or merge was performed.
