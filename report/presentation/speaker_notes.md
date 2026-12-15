# Speaker notes · Enhanced edition

Allow about 22 minutes. Click once for each numbered reveal, then advance. Audience examples are synthetic. Movie → Hotel always names the source first. Differences in pp are percentage points.

## 1. Cross-Domain Sentiment Analysis of Turkish Reviews Using LSTM Networks

We tested whether a sentiment classifier trained on one kind of Turkish review could handle another. I will first show what changed when we switched test domains, then separate the benefit of new labels from that of reusing a trained network.

Start by asking the audience to think of a review they recently wrote.

No builds. Advance after the explanation.

Transition: Let’s try two invented reviews before looking at any data.

**Instructor question**

What did the project contribute? We compared existing models under controlled transfer conditions in both directions.

**Sources**

Final report, Sections I and V.

## 2. Can a movie classifier understand a hotel review?

Our task assigns one polarity to the entire review. A single label can summarize opinions about different aspects. A vocabulary learned on films may represent some hotel terms poorly, and reversing the training domain changes which words are available.

Pause for a show of hands. The two clauses point in different directions. We did not run the model on these examples.


Click 1 — Ask whether the shared word ama is enough to transfer the judgment.

Transition: Now classify four short reviews yourselves.

**Instructor question**

Did we measure individual aspects? No. The aspect examples motivate the study. All evaluations use the original binary labels.

**Sources**

Final report, Sections I and III. Humir Sentiment Datasets, https://huggingface.co/datasets/Alaettin/Humir-Sentiment-Datasets Icons from https://lucide.dev/icons/clapperboard and https://lucide.dev/icons/bed-double.
ISC License

Copyright (c) 2026 Lucide Icons and Contributors

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

## 3. Can You Predict the Sentiment?

Ask for one quick answer per line. Mixed sentiment describes competing evaluations. Sarcasm describes how the speaker communicates a likely negative judgment. These interpretations are teaching examples, not model predictions.


Click 1 — Reveal the positive reading.

Click 2 — Show the effect of the negation.

Click 3 — Invite a binary vote before revealing the mixed reading.

Click 4 — Reveal the irony and ask why praise alone misleads.

Transition: The same challenge motivates the research questions.

**Instructor question**

Did the models predict four classes? No. Both classifiers predicted two classes.

**Sources**

Synthetic examples written for this talk. Label mapping in configs/preprocessing_config.json.

## 4. What changes when the topic changes?

Distinguish two questions. Testing the unchanged model measures direct transfer. Training on some target examples measures how well the model adapts. Both are needed before attributing a gain to pretraining.

No builds. Advance after the explanation.

Transition: These questions build on work in Turkish NLP and cross-domain learning.

**Instructor question**

Why use both directions? Reversing the domains changes the available training evidence and the test population.

**Sources**

Final report, Sections I and IV. Icon from https://lucide.dev/icons/brain-circuit.
ISC License

Copyright (c) 2026 Lucide Icons and Contributors

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

## 5. How earlier studies shaped the comparison

Çakıcı and colleagues compared Turkish sentiment tools across datasets. Ba Alawi and Bozkurt studied embedding choices. Monemi Rad and colleagues transferred LSTM weights between review topics, while Ijaz and colleagues compared adaptation across several datasets. We evaluated both direct and supervised transfer on the same two domains.

Direct the audience to the report for the full bibliographic entries.

No builds. Advance after the explanation.

Transition: The two collections differ in both size and writing style.

**Instructor question**

Is this a new architecture? We used a standard LSTM and focused on how the evaluation changes the conclusion.

**Sources**

Final report, Section II and references [1]–[4]. See report/final_report/references.bib for DOI records.

## 6. Two domains, 65,000 Turkish reviews

Counts precede filtering. The collections were unequal from the outset. Overall class balance does not imply that two domains have the same vocabulary or difficulty.


Click 1 — Introduce the larger movie source.

Click 2 — Introduce the hotel source and compare training opportunities.

Transition: The smaller collection also contains longer reviews.

**Instructor question**

Did we balance the two training corpora? No. The unequal sizes remain a confounder.

**Sources**

Final report, Section III. results/eda/tables/duplicate_summary.csv and missing_values.csv. https://huggingface.co/datasets/Alaettin/Humir-Sentiment-Datasets

## 7. Hotel reviews tended to be longer

The original 65,000 reviews were evenly divided by polarity overall. All six fields were complete. Read the vertical axis as density, so the two distributions remain comparable despite the unequal sample sizes. The tail extends beyond the displayed range.

Explain that a fixed length can clip information at the end of unusually long reviews.

No builds. Advance after the explanation.

Transition: We first normalized text without discarding its Turkish spelling.

**Instructor question**

Are the longest reviews 500 words? The actual maxima were 2,724 for hotels and 1,566 for movies.

**Sources**

results/eda/tables/word_statistics.csv, missing_values.csv and duplicate_summary.csv. Plot from results/eda/figures/03_word_count_distribution.png.

## 8. From Turkish text to model input

The cleaning order was HTML and whitespace, NFC, contact masking, Turkish lowercasing, then final whitespace normalization. The diagram combines related operations. The model-specific paths diverge after tokenization.


Click 1 — Introduce the text normalization rules.

Click 2 — Explain why punctuation may remain attached to words.

Click 3 — Contrast sparse features with padded integer sequences.

Transition: We also separated the underlying reviews before learning features.

**Instructor question**

Did the cleaning remove negative words? No stop-word removal or stemming was applied.

**Sources**

src/preprocessing.py, src/lstm.py, src/baseline.py and configs/preprocessing_config.json.

## 9. How did we prevent leakage?

We decoded HTML, normalized Unicode and whitespace, masked contact patterns and applied Turkish casing for dotted and dotless I. We removed 27 conflicting rows, 15 cross-domain overlaps and 575 duplicates in order. We retained negative as 0 and positive as 1. Both representations learned only from source training text.

These are new 80/10/10 partitions, with rounding to whole reviews.

No builds. Advance after the explanation.

Transition: With the partitions fixed, we could compare the models.

**Instructor question**

Can paraphrases cross partitions? Yes. Exact checks cannot exclude near duplicates.

**Sources**

src/preprocessing.py and src/data_quality.py. results/preprocessing/data_removal_summary.csv, split_summary.csv and saved_dataset_leakage_validation.csv.

## 10. How the experiments fit together

Keep the first four clicks brisk. Separate the source model search from supervised adaptation. Earlier test results had been seen during the project, so later inference remains exploratory.


Click 1 — Load Humir.

Click 2 — Inspect length, duplicates and balance.

Click 3 — Establish the linear baseline.

Click 4 — Train separate source LSTMs.

Click 5 — Select on validation data.

Click 6 — Freeze source weights for direct tests.

Click 7 — Add target supervision and matched scratch runs.

Click 8 — Examine paired errors, retention and calibration.

Transition: First, consider what a linear classifier can learn from word counts.

**Instructor question**

Are all 180 evaluations independent models? No. The same trained weights can be evaluated on two domains.

**Sources**

Final report, Section V. report/final_report/experiment_summary.md.

## 11. How can a linear model recognize sentiment?

The example is hypothetical and makes no claim about measured token frequencies. Sublinear term frequency dampens repetition. Smoothed inverse document frequency downweights common features. We normalized each row and searched 33 settings per source.


Click 1 — Explain why repetition and rarity both matter.

Click 2 — Introduce the probability and the role of this baseline.

Transition: An LSTM can also read the sequence in order.

**Instructor question**

Did you learn IDF from test data? No. The fitted vectorizer only transformed held-out inputs.

**Sources**

src/baseline.py and configs/baseline_movie_final.json, baseline_hotel_final.json. Final report, Section IV.

## 12. How does the LSTM use word order?

LR provided a check on how much predictive information the word features carried. The LSTM processed sequences in order. We trained it with Adam and binary cross-entropy and kept the minimum validation loss checkpoint. Three finalists competed on mean validation Macro F1 over three seeds.

The initial 128-step window truncates the tail of longer inputs and masks right padding. The selected models later used 512 steps.


Click 1 — Show the embedding lookup.

Click 2 — Trace information through the recurrent state.

Click 3 — Reveal dropout and the one-unit sigmoid output.

Transition: Now consider what changed during the source search.

**Instructor question**

Why include LR? It tests how far simple lexical cues can take us before adding recurrent parameters.

**Sources**

configs/baseline_movie_final.json, configs/baseline_hotel_final.json, configs/lstm_tuning_config.json, src/models.py and src/lstm_tuning.py.

## 13. Tuning shrank the hotel model by 70.04%

We searched vocabulary size and length, then embedding size, recurrent width, dropout, learning rate and batch size in stages. Hotel used a 30,000-entry vocabulary with 64-dimensional embeddings and 32 units. Movie retained 50,000 entries, 128 dimensions and 64 units. Both improved in-domain.

We used batches of 64 and at most 15 epochs. The selected movie dropout was 0.2 with Adam rate 0.0005. Hotel used 0.5 and 0.001. The parameter count excludes optimizer state.


Click 1 — Explain the movie trade-off.

Click 2 — Point to the smaller hotel architecture and the gain in the reverse direction.

Transition: The direct test table shows where LR fits in.

**Instructor question**

Why can transfer decline? Source validation rewards performance on the source distribution. No target test score entered that ranking.

**Sources**

configs/hotel_lstm_optimized_config.json, configs/movie_lstm_optimized_config.json and results/comprehensive_analysis/tables/tuning_changes.csv.

## 14. Tuned logistic regression led all four direct tests

Compare models across each row. LR led even on the two cross-domain tests. The saved LR model and vectorizer pairs reproduced historical aggregate classification metrics. Missing Day 4 hashes prevent a claim that all original predictions were identical.

Read across one row to keep the test population fixed. The LR lead is numerical on all rows. The significance test asks a different question about correctness.


Click 1 — Qualify the four numerical wins with the paired accuracy result.

Transition: Next, hold the fitted model fixed and switch the test domain.

**Instructor question**

Why omit initial LR from this table? Its paired initial and optimized scores were on validation data.

**Sources**

results/comprehensive_analysis/tables/model_comparison.csv and agreement_mcnemar_bootstrap_holm.csv. results/comprehensive_analysis/metadata/lr_recovery.json.

## 15. The transfer gap depended on direction

The movie source had nearly five times as many training reviews. The hotel classifier also had a smaller vocabulary. A gap compares performance on different populations. The initial LSTM gaps were 2.64 and 28.70 pp. Tuned LR gaps were 3.16 and 23.44 pp.


Click 1 — Reveal the smaller drop from movies to hotels.

Click 2 — Compare it with the reverse direction.

Transition: Can supervision on the new domain close part of that gap?

**Instructor question**

Did you control for dataset size? Equal-size source training remains future work.

**Sources**

results/comprehensive_analysis/tables/transfer_gaps.csv and figures/transfer_gap.png.

## 16. How did we transfer between domains?

We sampled nested class-stratified subsets for seeds 42, 123 and 2026. At 10% we selected rates on target validation data, screening scratch separately. We kept the validation partition fixed across all six ratios. This comparison asks what is gained by starting with learned weights under those protocols.

Both arrows describe transfer of a classifier. Target test labels never update weights.


Click 1 — Trace Movie → Hotel.

Click 2 — Reverse the domains and point out the change of source model.

Transition: What exactly do we allow to change during adaptation?

**Instructor question**

Why freeze the vocabulary? It preserves the alignment between token IDs and source embedding rows, but new forms still share the unknown token.

**Sources**

src/domain_adaptation.py and configs/domain_adaptation_config.json. Final report, Section IV.

## 17. Which layers should we update?

The output classifier is always trainable. We screened each strategy at three learning rates and used seeds 42, 123 and 2026 for the selected rates. Each strategy started from the same original source checkpoint.


Click 1 — Reveal the classifier-only update.

Click 2 — Add the recurrent weights while keeping embeddings frozen.

Click 3 — Allow all learned weights to change.

Transition: Full updates won among the three strategies. Do they also beat random initialization?

**Instructor question**

Does a fixed vocabulary freeze the embedding weights? No. Full updates can move embedding rows while keeping their IDs fixed.

**Sources**

src/domain_adaptation.py, configs/domain_adaptation_config.json and both results/domain_adaptation direction tables/strategies.csv.

## 18. What do pretrained weights add?

We chose the scratch learning rate separately at 10%. Rates were 0.0005 for hotel targets and 0.001 for movie targets. Full tuning used 0.0005 in both directions. Scratch retains vocabulary information from the source, so this comparison addresses learned weights.


Click 1 — Start from the source checkpoint.

Click 2 — Repeat with random initialization.

Transition: Look first at the 10% reference condition.

**Instructor question**

Why not compare only with the independent target-only model? Its vocabulary, training size and architecture can differ.

**Sources**

Final report, Sections IV–V. src/domain_adaptation.py and both directions’ tables/stage_D.csv.

## 19. At 10%, full updates led the fine-tuning strategies

Head-only training changed just the output classifier. Partial updates also moved the LSTM but kept the embeddings fixed. Full updates let the embeddings change as well. Validation favored full updates in both directions, so the six-ratio analysis used that strategy.

The 10% target subsets contain 893 hotel or 4,258 movie reviews, plus the full validation sets.


Click 1 — Point out the difference between winning among fine-tuning strategies and beating scratch.

Transition: The largest separation appears at the smallest training fraction.

**Instructor question**

Was full tuning always better than scratch? On movies at 10% it trailed by 0.26 percentage points despite a large improvement over zero-shot.

**Sources**

results/domain_adaptation/ in each direction, tables/strategies.csv. results/comprehensive_analysis/tables/adaptation_summary.csv, target rows.

## 20. Source weights helped most at 1% of target training data

The 1% subsets contained 89 hotel and 426 movie training reviews. Point to the leftmost gap in each panel. The vertical scales differ. At 5% the gains fell below two points. Scratch led on movies at 10% and above. At 1% both methods also had 1,116 hotel or 5,322 movie validation labels. The small fractions describe the training pool only.

The curves show means with one standard deviation. The upper reference comes from the separately tuned target-only LSTM. At 25% on hotels, scratch also narrowly overtook full updates.


Click 1 — Point to the leftmost hotel result and reveal the larger gain.

Click 2 — Reveal the movie gain and follow the curves as they converge.

Transition: We also measured what happened to the original source task.

**Instructor question**

Are these results based on just 89 labels in total? No. The full labeled validation set provided additional supervision for model selection.

**Sources**

results/comprehensive_analysis/tables/gain_summary.csv, adaptation_summary.csv and figures/Macro_F1.png. results/domain_adaptation/ in each direction, tables/stage_C.csv.

## 21. Full updates retained about 98% of source Macro F1

Each point labels a target training fraction. The horizontal axis measures improvement over zero-shot. The vertical axis divides the adapted source score by its original value. At 10% source losses were 1.44 and 1.53 points. The decline was limited and did not increase at every step.

At 100%, movie-source retention was 97.13% and hotel-source retention 95.58%. The decline was limited, with differences between strategies and ratios.


Click 1 — Compare the target gain with the original movie loss.

Click 2 — Show the larger target gain with similar relative retention in reverse.

Transition: Next, examine whether unknown words identify the mistakes.

**Instructor question**

Is this catastrophic forgetting? The retained scores suggest modest degradation within these two domains.

**Sources**

results/comprehensive_analysis/tables/gain_summary.csv and figures/retention_percent.png. Three-seed means.

## 22. Unfamiliar words correlated weakly with errors

We counted unknown tokens after truncation and excluded padding. The hotel source missed a higher share of movie tokens. Within each direction, reviews with higher unknown fractions were only slightly more likely to be misclassified. We measured length before truncation.

Within each direction, we correlated per-review OOV or original token count with a binary error indicator. Weak association does not rule out context-specific effects.

No builds. Advance after the explanation.

Transition: Confidence may reveal another part of the problem.

**Instructor question**

Does weak correlation mean OOV has no effect? It leaves nonlinear and context-specific effects open. We did not manipulate coverage independently.

**Sources**

results/comprehensive_analysis/tables/verified_oov.csv and associations.csv, all-review stratum.

## 23. Did the estimated probabilities match accuracy?

The diagonal marks equality between confidence and observed accuracy. Each bin spans five confidence points. Top-label ECE weights the absolute bin gaps by review count. Brier score measures squared probability error. Hotel ECE also fell, from 0.0348 to 0.0278.

A top-label confidence of 0.8 means the model assigns 80% probability to its predicted class. In a well-calibrated bin, about 80% of those predictions should be correct.


Click 1 — Compare the movie curves against the diagonal, then reveal the numerical changes.

Transition: How much support do paired tests give the performance differences?

**Instructor question**

Which model was best calibrated? At 10% scratch had slightly lower ECE than full tuning in both directions.

**Sources**

results/comprehensive_analysis/tables/confidence.csv, calibration_bins.csv and figures/reliability.png.

## 24. Which differences held up in paired tests?

McNemar uses paired disagreements in correctness. Holm controls the family of 26 accuracy tests. The table uses 5,000 paired resamples per comparison, stratified by label. These individual intervals have no multiplicity adjustment and exclude training variability. Full updates also beat head-only and partial updates at 10% on accuracy in both directions.

For Hotel to Movie at 1% and seed 42 (D19), full fine-tuning gained 7.02 pp over matched scratch in Macro F1, with a 95% bootstrap CI of [5.55, 8.51] pp. The other 16 tests do not prove equivalence. Tuned LR led tuned LSTM on Hotel → Movie accuracy with adjusted p = 0.0411. The intervals condition on the fitted models.


Click 1 — After explaining the null hypothesis, reveal the number passing Holm correction.

Transition: Now examine the language behind selected changes in correctness.

**Instructor question**

Why do the effects differ from the learning curves? Here the models use seed 42 only. The curves average three seeds.

**Sources**

results/comprehensive_analysis/tables/agreement_mcnemar_bootstrap_holm.csv, D06 and D19 for the intervals. See also C05, C18, E12, E13, E25 and E26.

## 25. What made individual reviews hard to classify?

The sample was deterministic and balanced by transition. For example, the hotel analysis selected ten of 99 corrected errors but ten of only 18 new errors. Category frequencies therefore cannot estimate prevalence. Possible ambiguity also differs from a verified wrong label.

Mixed sentiment accounted for 18 primary annotations, sarcasm or irony for 10, negation for eight and domain-specific vocabulary for five. The researcher confirmed possible ambiguity, not incorrect labels. These selected categories do not prove causes and cannot be generalized to the full tests. Independent annotation and agreement assessment remain future work.

No builds. Advance after the explanation.

Transition: The practical choice also depends on the cost of adaptation.

**Instructor question**

Did two reviewers agree? There was no independent second annotation or agreement estimate. That remains future work.

**Sources**

results/comprehensive_analysis/error_analysis/sampling_counts.csv and results/qualitative_analysis/qualitative_category_counts.csv. Researcher disclosure in final report, Section VI. results/qualitative_analysis/qualitative_category_distribution.png and qualitative_annotations_no_text.csv.

## 26. When did transfer save training time?

The last column adds only the selected source fit. It excludes the hyperparameter search, data processing and other pipeline costs. The runs used different runtime environments across project stages. Treat these times as observations for these runs.

Separate the cost of an extra target run from the cost of acquiring a source model.

No builds. Advance after the explanation.

Transition: Before making recommendations, consider the constraints on these comparisons.

**Instructor question**

Does freezing more layers guarantee a faster run? Epoch count and stopping also matter. We did not benchmark a deployment environment.

**Sources**

results/comprehensive_analysis/tables/training_efficiency.csv, 10% target rows. Final report, Section VI.

## 27. Limitations

The saved LR model and vectorizer pairs reproduced aggregate historical classification scores. We recovered those predictions later. Their original per-review identity cannot be established. Only six possible ambiguities were personally checked.

No builds. Advance after the explanation.

Transition: Each limitation suggests a concrete follow-up.

**Instructor question**

Can the results establish a causal role for vocabulary size? No. The study did not manipulate that factor in isolation.

**Sources**

Final report, Section VIII. results/comprehensive_analysis/metadata/limitations.json and lr_recovery.json.

## 28. Future work

A follow-up could keep the same split policy and predeclare comparisons before collecting fresh test labels. Subword models might address suffix variation, but they were not evaluated here. Independent review and agreement assessment are reserved for a possible publication.

No builds. Advance after the explanation.

Transition: With those boundaries clear, return to the original question.

**Instructor question**

Were transformers or subword models tested? No. These are prospective extensions.

**Sources**

Final report, Section VIII. Proposed extensions from the presentation brief.

## 29. Conclusion

Our evidence supports checking a sparse baseline before choosing an LSTM. If a checkpoint already exists and training labels are scarce, full tuning deserves comparison with matched scratch. With more examples the extra benefit may be small. Frozen vocabularies and unequal capacities remain confounders.

Recall the opening pair of synthetic reviews. Shared expressions can help, but performance changes when the training source is reversed.


Click 1 — Summarize the asymmetry and LR result.

Click 2 — Explain the limits of source tuning and coverage.

Click 3 — Connect target improvement with source retention.

Click 4 — Return to the 1% result.

Click 5 — Pause on the practical takeaway.

Transition: Invite questions about the comparison or the validation budget.

**Instructor question**

What would strengthen publication claims? Add independent human annotation, more training seeds and prespecified comparisons on untouched data.

**Sources**

Final report, Sections VII–IX. results/comprehensive_analysis/metadata/limitations.json.

## 30. Thank You!

Thank the instructor and audience. Leave this slide on screen. If there is a pause, ask which model they would choose for the first 89 labeled hotel training reviews.


Click 1 — Reveal the invitation for discussion.

Transition: For questions about the 1% comparison, return to slide 20. For paired inference, return to slide 24.

**Instructor question**

What is the safest practical recommendation? Evaluate a sparse baseline and compare transfer with matched scratch under the actual labeling budget.

**Sources**

Final report, title block and Section IX. Illustration generated for this presentation.
