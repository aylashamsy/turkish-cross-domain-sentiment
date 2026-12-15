# Instructor questions and answers

[Paper](../final_report/final_report.pdf) · [Tables and evidence](../final_report/experiment_summary.md) · [Speaker notes](speaker_notes.md)

## Research design

### 1. Why use an LSTM for Turkish sentiment?
An LSTM processes ordered tokens and can preserve context across words. That gives us a way to test whether learned sequence representations transfer across subjects. Turkish suffixes can still produce many distinct surface forms under whitespace tokenization.

### 2. What exactly is domain shift here?
The label space stays binary while the topic, word distributions and review lengths change. A model trained to classify movie reviews may rely on expressions rarely used in hotel reviews. We measured the consequences of switching test domains.

### 3. Why test both directions?
The source corpus changes as well as the target. Tuned LSTM lost 4.45 percentage points (pp) when trained on movies and 24.80 when trained on hotels. One direction alone would give a misleading impression of robustness.

### 4. Why was Hotel → Movie harder?
Movie training had 42,576 examples versus 8,929 for hotels. The tuned hotel model had a smaller vocabulary and encountered more unknown target tokens. Differences in test difficulty may also matter. We did not isolate these factors or run an equal-size control.

### 5. How did you prevent leakage?
We filtered conflicting texts, cross-domain overlaps and duplicates before stratified splitting. All 15 partition pairs had zero shared review IDs and exact cleaned texts. Token and TF-IDF mappings used training data only. Near duplicates are still possible. We had seen earlier test results, which limits the later statistical claims.

### 6. Why retain stop words and punctuation?
We kept the original preprocessing pipeline. Removing common words could discard polarity cues, and punctuation may carry emphasis. We did not run an ablation to estimate their contribution.

## Models and optimization

### 7. What does TF-IDF measure?
Term frequency reflects how often a word or phrase occurs in a document. Inverse document frequency reduces the weight of terms common across documents. We used sublinear frequency, smoothed IDF and L2 normalization before LR.

### 8. Why did LR lead the direct comparisons?
One plausible explanation is that a sparse linear boundary captured useful polarity words and short phrases. We did not isolate this mechanism. LR led numerically in all four comparisons, but only Hotel → Movie showed a Holm-significant accuracy advantage over tuned LSTM.

### 9. Why are the initial LR scores missing from the main test table?
The initial-versus-optimized LR table uses validation data. For instance, movie validation Macro F1 rose from 0.896646 to 0.905669. The selected LR scored 0.902685 on movie test reviews. Comparing validation with test would mix protocols.

### 10. How did the LSTM search select models?
We searched vocabulary and length, revisited combinations, then varied model dimensions, dropout, learning rate and batch size. Each source had 37 trial records. We ranked validation Macro F1 at the minimum validation loss checkpoint and compared three finalists over three seeds. The selected seed-42 checkpoint supplied the weights for transfer.

### 11. How could the hotel model shrink while improving?
Its embedding table fell from 50,000 × 128 to 30,000 × 64 and recurrent width fell from 64 to 32. Total parameters dropped 70.04%. The 512-step input window is longer, but recurrent weights are shared across steps. Multiple settings changed together, so the parameter reduction alone cannot explain the improvement.

### 12. Why did movie tuning reduce hotel performance?
The selection criterion used movie validation data. It favored a configuration that improved movie test Macro F1 by 0.25 pp but reduced hotel Macro F1 by 1.56 pp. Cross-domain robustness was outside that objective.

## Transfer and retention

### 13. What distinguishes zero-shot testing from fine-tuning?
Here zero-shot means applying the trained source classifier without target updates. Fine-tuning starts from source weights, uses a labeled target training subset and relies on a labeled target validation set for stopping and selection.

### 14. Which weights changed?
Head-only updated the output layer. Partial updated the recurrent layer and head. Full also updated the embedding weights. The token-to-ID mapping stayed fixed in every case. Each run restarted independently from its source checkpoint.

### 15. Why keep the vocabulary fixed?
Each ID must refer to the same embedding row after transfer. A shared mapping also makes the scratch comparison easier to interpret. The cost is that distinct unseen words share one unknown ID even after full adaptation.

### 16. What does matched scratch control for?
It uses the corresponding source architecture, vocabulary and identical target subset, with random trainable weights and its own validation-selected learning rate. It still uses source vocabulary information. An independently tuned target-only model instead fits a target vocabulary and may use a different architecture.

### 17. Why did transfer help most at 1%?
A small target subset offers little evidence for learning many weights from random initialization. Prior weights may help under those conditions. On hotels, 1% scratch performance also varied considerably across seeds. The evidence establishes the pattern in these runs, without identifying its cause.

### 18. Did you need only 89 labels?
No. We used 89 hotel training reviews plus 1,116 labeled validation reviews. In reverse we used 426 movie training reviews plus 5,322 validation reviews. The percentages describe training fractions, not total labeling cost.

### 19. How do adaptation and transfer gains differ?
Adaptation gain subtracts zero-shot performance. Transfer gain subtracts matched scratch performance. With 10% movie training data, full fine-tuning gained 11.87 pp over zero-shot yet trailed scratch by 0.26 pp. Access to target labels clearly helped, but source initialization offered no mean advantage there.

### 20. Was there catastrophic forgetting?
That term describes substantial loss of a previously learned ability. At 10%, the original movie and hotel scores fell by 1.44 and 1.53 pp. Relative retention was 98.40% and 98.39%. These results show limited degradation, even though retention fell further at full training size.

### 21. Was transfer faster?
At 10%, adapting an available movie checkpoint took 11.90 seconds on average versus 25.33 from scratch. Adding the selected movie source fit raised transfer to 64.25 seconds. The reverse incremental times were similar. Hardware, runtimes and excluded search costs limit generalization.

## Evaluation and credibility

### 22. Why use Macro F1?
We compute F1 separately for each polarity and give the two scores equal weight. Accuracy counts all correct predictions equally. The classes are close to balanced, so the summaries often track each other, but they answer different questions.

### 23. What is OOV, and does it predict errors?
Out-of-vocabulary tokens map to the unknown ID. We divided unknown occurrences by nonpadding tokens after truncation. Test rates were 25.26% on hotels and 34.19% on movies. Within-direction zero-shot error correlations with review OOV fraction were only 0.023 and 0.046.

### 24. How do Brier score and ECE differ?
Brier score averages squared errors of positive-class probabilities. Top-label ECE compares confidence with observed correctness inside bins, weighted by bin size. A lower ECE can coexist with a higher Brier score, as it did for hotel scratch versus full updates at 10%.

### 25. What does exact McNemar testing tell us?
For paired reviews, count those where only model A is correct and those where only B is correct. Conditional on their total, a two-sided binomial test checks equal chances under the null. It tests paired correctness differences. Macro F1 is a separate outcome.

### 26. Why use Holm correction?
Testing 26 pairs gives many chances for false positives. Holm orders the p-values and applies progressively less stringent thresholds while controlling family-wise error at 0.05. Ten tests passed. The other 16 do not prove equality.

### 27. Why do the bootstrap effects differ from the learning curves?
The primary protocol fixed seed 42 so each comparison has one prediction per model per review. The curves average seeds 42, 123 and 2026. For the intervals we resampled paired reviews within each true class 5,000 times and took percentile endpoints. These individual intervals omit training-run variability and have no multiplicity correction.

### 28. Can we trust the LR predictions?
Saved vectorizers and models reproduced the historical aggregate classification metrics. The recovered predictions support the reported paired analysis, with a provenance limitation. Missing original Day 4 fingerprints prevent proof of exact per-review identity.

### 29. How reliable are the qualitative categories?
AI assisted the initial annotation of 60 deterministically selected cases. The researcher subsequently checked and confirmed six possible label ambiguities. The remaining 54 lack systematic human verification. Each direction contributed ten fixed, ten new and ten persistent errors. No label changed. The sample cannot establish category prevalence, causation or inter-annotator agreement.

### 30. What would you change before publication?
Prespecify comparisons and reserve fresh tests. Match source sizes and model capacity, include validation labels in the budget, compare vocabulary updates and add domains and seeds. Obtain independent annotations and report agreement. Archive permitted prediction fingerprints and complete compute costs from the start.
