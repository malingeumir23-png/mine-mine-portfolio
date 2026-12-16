# Results, Tuning and Discussion

***Group 1· Narrative Report, Phase 4 of 5***

Alex Ablanque Jr · Leann Joy Budlong · Eumir Maling · Kathryn Leigh Martinito · Andrea Keavy Ocay · Kent Ormillada

## Evaluation Methods and Metrics

Before evaluation, each model was tuned by random search (Bergstra & Bengio, 2012) with the same budget of 8 trials, ranked by validation macro F1 only. The best configuration was retrained for the full number of epochs and adopted only if it beat the default model on validation. The final models were then scored once on the 426-clip official test set, which played no part in training or tuning.

The primary metric is macro F1, which averages the F1 score of each sign with equal weight so that poorly recognised signs cannot hide behind well recognised ones. Accuracy, macro precision and macro recall are also reported. Uncertainty was estimated with 1,000 bootstrap resamples of the test clips (Efron & Tibshirani, 1993), reported as a 95% percentile interval. These intervals reflect uncertainty from the finite test sample only; they do not capture variation from training randomness, because each model was trained once with a single seed.

Table 1. The four experiments

| **Experiment**                 | **Question**                                          | **Measures**                                                                                                 |
|--------------------------------|-------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|
| 1\. Classification performance | Which model recognises signs best?                    | Test metrics, intervals, confusion matrix                                                                    |
| 2\. Temporal information       | Does modelling frame order help?                      | Overall and per-sign F1, CNN against CNN-LSTM                                                                |
| 3\. Robustness                 | How do models cope with changed recording conditions? | Macro F1 after brightness ×0.5 and ×1.5, Gaussian noise (σ = 15), resolution reduced to 40%, and an 8% shift |
| 4\. Efficiency                 | What does each model cost to run?                     | Parameters, file size, training time, inference time including preprocessing                                 |

In Experiment 3, hands were detected again on each perturbed video, so the Landmark-GRU was tested end to end. In Experiment 4, preprocessing time is included because the Landmark-GRU cannot run without MediaPipe.

## Training and Validation Results

Tuning improved all three models on validation, and every tuned configuration was adopted

Table 2. Validation macro F1 before and after tuning

| **Model**    | **Default validation F1** | **Tuned validation F1** | **Tuned settings adopted**                                                 | **Epochs (final)** |
|--------------|---------------------------|-------------------------|----------------------------------------------------------------------------|--------------------|
| CNN          | 0.619                     | 0.882                   | lr 8.6 × 10⁻⁴, weight decay 5.5 × 10⁻⁴, 8 frames per step                  | 30                 |
| CNN-LSTM     | 0.570                     | 0.820                   | lr 8.6 × 10⁻⁴, weight decay 5.5 × 10⁻⁴, LSTM size 512                      | 30                 |
| Landmark-GRU | 0.941                     | 0.948                   | lr 3.0 × 10⁻³, weight decay 8.2 × 10⁻⁵, GRU size 256, 1 layer, dropout 0.2 | 84 (early stop)    |

The image models gained about 0.25 each, mainly from a learning rate almost three times the default, which confirms that an equal tuning budget was needed for a fair comparison. Both were still improving at their 30-epoch limit, so they may be under-trained. The Landmark-GRU was already strong and gained little. The ranking did not change. Because the best of eight trials was picked on a small validation set (about three clips per sign), these validation scores are slightly optimistic, and the test results below are the reliable figures.

## Experiment 1: Classification Performance

Table 3: Experiment 1 test performance

| **Model**    | **Accuracy** | **Macro precision** | **Macro recall** | **Macro F1** | **Macro F1 95% interval** |
|--------------|--------------|---------------------|------------------|--------------|---------------------------|
| CNN          | 0.878        | 0.910               | 0.882            | 0.882        | 0.841, 0.898              |
| CNN-LSTM     | 0.843        | 0.855               | 0.847            | 0.834        | 0.793, 0.849              |
| Landmark-GRU | 0.939        | 0.952               | 0.941            | **0.941**    | 0.909, 0.954              |

The Landmark-GRU scored highest, and its interval does not overlap the CNN's, so its lead of about six points is unlikely to be chance alone. The CNN and CNN-LSTM intervals overlap slightly (0.841 to 0.849), so the gap between them is less certain. Each estimate sits near the top of its interval, likely because bootstrap resamples sometimes leave a sign without any test clip, which lowers macro F1; the intervals are therefore a rough guide.

## Experiment 2: Contribution of Temporal Information

Under this training budget, modelling frame order did not help: the CNN-LSTM's macro F1 (0.834) was 0.048 below the CNN's (0.882). About 58 of the 105 signs changed little (Figure 1), and the losses were larger than the gains. The largest gains were for GOOD AFTERNOON (0.50 to 0.80), UNCLE (0.40 to 0.67) and APRIL (0.25 to 0.46), and GOOD EVENING also gained (0.60 to 0.75), which fits the idea that time helps separate related greetings. The largest losses were for JULY and JUNE, which fell to 0.00, and for FIVE and BLIND (1.00 to 0.40). Several of the affected signs are months, the same category where most errors occur (Section 4.8). With about four test clips per sign, one clip can move a sign's F1 by 0.2 or more, so these per-sign results are hypotheses rather than findings.

![Per-sign change in test F1](images/phase4/media/image1.png)

Figure 1. Per-sign change in test F1 from temporal modelling (CNN-LSTM minus CNN).

The weaker CNN-LSTM result is more likely a training issue than evidence that movement does not matter. The LSTM adds about 2.2 million parameters to learn from about 13 training clips per sign, learned more slowly than the CNN, and was still improving when training stopped.

**Answer to research question 1.** Under the conditions of this study, adding an LSTM to model frame order did not improve recognition: the CNN-LSTM scored 0.048 lower in macro F1, with slightly overlapping intervals. This does not show that temporal information is unimportant for FSL, because the comparison is not a pure ablation, neither image model has converged, and per-sign effects cannot be resolved with about four test clips per sign.

## Experiment 3: robustness to recording conditions (macro F1)

Table 4. Test macro F1 under each condition (change from clean in parentheses)

| **Model**    | **Clean** | **Darker**     | **Brighter**   | **Noise**      | **Low resolution** | **Shift**      |
|--------------|-----------|----------------|----------------|----------------|--------------------|----------------|
| CNN          | 0.882     | 0.826 (−0.056) | 0.836 (−0.046  | 0.887 (+0.005) | 0.856 (−0.025)     | 0.747 (−0.134) |
| CNN-LSTM     | 0.834     | 0.699 (−0.135) | 0.825 (−0.009) | 0.852 (+0.018) | 0.829 (−0.005)     | 0.690 (−0.144) |
| Landmark-GRU | 0.941     | 0.935 (−0.006) | 0.905 (−0.036) | 0.923 (−0.018) | 0.931 (−0.010)     | 0.930 (−0.010) |

![Change in macro F1 under perturbation](images/phase4/media/image2.png)

Figure 2. Change in test macro F1 from the clean score under each perturbation.

The clean column matches Table 3, which confirms that the perturbation pipeline behaves like the main evaluation. The Landmark-GRU lost at most 0.036, while the image models lost up to 0.144.

**Shift.** The 8% shift caused the largest drop for both image models. In the 160-pixel input it moves the picture about 13 pixels horizontally and 7 vertically, only slightly beyond the ±10-pixel shift used in training, and training shifts also introduce black padding. The size of the drop is therefore larger than this small difference alone would suggest, and the experiment does not isolate its cause. The Landmark-GRU barely changed, which is consistent with its wrist-relative features: a shift alters only the two wrist-position values.

**Brightness.** Both settings lie outside the training range (×0.7 to ×1.3). Darkening affected the CNN-LSTM far more than the CNN (−0.135 against −0.056), for reasons the experiment cannot establish. Brightening produced the Landmark-GRU's largest drop (−0.036); because detection rates on the perturbed clips were not recorded, it cannot be determined whether this reflects missed hand detections.

**Low resolution and noise.** These perturbations were weak for the image models because of preprocessing. The image models receive frames at 25% of the original size, so most detail removed by the 40% reduction is also lost in normal preprocessing. The same downscaling averages 4 × 4 pixel blocks, which reduces the added noise from σ = 15 to about σ ≈ 3.75, weaker than the noise already used in training augmentation (σ ≈ 5). The small gains under noise (+0.005 and +0.018) therefore do not indicate improved performance; they correspond to a few clips, fall well within the width of the Table 3 intervals, and come from a single random noise pattern.

**Answer to research question 3.** Within the conditions tested, the Landmark-GRU was the most robust model, losing at most 0.036 macro F1, whereas the image models lost up to 0.144, mainly under a camera shift. The tests change image quality and camera position on the same clips, at one setting each, and do not cover new signers, backgrounds or physical cameras. Two of the perturbations were weak for the image models, and hand-detection rates under perturbation were not recorded.

## Experiment 4: Computational Efficiency

Table 5. Model size and per-clip speed

| **Model**    | **Parameters (M)** | **File size (MB)** | **Training time (min)** | **Model, GPU (ms)** | **Model, CPU (ms)** | **Preprocessing (ms)** | **End to end (ms)** |
|--------------|--------------------|--------------------|-------------------------|---------------------|---------------------|------------------------|---------------------|
| CNN          | 0.99               | 3.90               | 7.2                     | 6.55                | 6.55                | 4.13                   | 10.68               |
| CNN-LSTM     | 3.21               | 12.39              | 12.0                    | 6.94                | 15.00               | 4.13                   | 11.07               |
| Landmark-GRU | 0.93               | 3.56               | 2.1                     | 2.49                | 3.45                | 421.42                 | 423.91              |

As a network, the Landmark-GRU is the cheapest: smallest, fastest to train and about four times faster than the image models on a CPU. Its full pipeline is the slowest, however, because MediaPipe must process all 32 frames, taking 421 ms per clip against 4 ms of letterboxing for the image models. Peak inference memory was similar for all three (60 to 67 MB). In a live webcam application, landmarks would be computed as frames arrive, roughly 13 ms per frame by simple division; this estimate was not measured.

## Comparative Model Analysis

Table 6. Summary of the three models

| Model        | Accuracy                 | Robustness                      | Cost                                                 | Overall                                 |
|--------------|--------------------------|---------------------------------|------------------------------------------------------|-----------------------------------------|
| Landmark-GRU | Highest (macro F1 0.941) | Highest (worst drop 0.036)      | Smallest network; slowest pipeline (424 ms per clip) | Best accuracy and robustness            |
| CNN          | Second (0.882)           | Sensitive to shift (−0.134)     | Small and fast (11 ms per clip)                      | Best speed for its accuracy             |
| CNN-LSTM     | Lowest (0.834)           | Sensitive to shift and darkness | Largest network (3.21 M parameters)                  | No advantage over the CNN in this setup |

The results answer the three research questions. First, temporal modelling did not improve recognition under this budget. Second, hand landmarks did more than match the full-image models: the Landmark-GRU scored 0.107 above the CNN-LSTM with under a third of its parameters, though landmark detection makes its full pipeline the slowest. It did so despite a 34.65% hand-detection rate, which suggests the frames where hands are visible carry most of the information, and its wrist-relative features leave little background or position to memorise. Third, the Landmark-GRU was the most robust to change recording conditions.

For a webcam application, the Landmark-GRU is therefore the strongest candidate, provided its per-frame landmark cost holds up in a real-time test. These conclusions rest on one dataset recorded in one setting, one random seed and about four test clips per sign, and they say nothing about signers the models have not seen.

## Error Analysis

The Landmark-GRU misclassified about 26 of the 426 test clips, and the errors are concentrated rather than random. The confusion matrix (Figure 3) shows most of them inside one block of neighbouring classes, ids 23 to 41, which labels.csv identifies as the numbers FOUR to TEN and the twelve months of the CALENDAR category.

Table 7. Most frequent confusions of the Landmark-GRU

| **True sign** | **Predicted as** | **Clips** | **Category**          |
|---------------|------------------|-----------|-----------------------|
| AUGUST        | SEPTEMBER        | 3         | Calendar              |
| DECEMBER      | NOVEMBER         | 2         | Calendar              |
| SEVEN         | FOUR             | 2         | Number                |
| OCTOBER       | SEPTEMBER        | 1         | Calendar              |
| SEPTEMBER     | AUGUST           | 1         | Calendar              |
| DECEMBER      | MAY              | 1         | Calendar              |
| UNCLE         | PARENTS          | 1         | Family                |
| UNCLE         | CHICKEN          | 1         | Family/Food           |
| MOTHER        | I’M FINE         | 1         | Family / Greeting     |
| BLIND         | WINE             | 1         | Relationships / Drink |

![Landmark-GRU confusion matrix](images/phase4/media/image3.png)

Figure 3. Confusion matrix of the Landmark-GRU on the test set (rows: true sign; columns: predicted sign).

Three patterns stand out. First, the months account for most errors, and the confusions are almost all between neighbouring months (AUGUST, SEPTEMBER and OCTOBER; NOVEMBER and DECEMBER), which suggests these signs share similar hand shapes or movements and differ only in details the model did not capture. Second, SEVEN was mistaken for FOUR; number signs differ mainly in which fingers are extended, a fine detail that is hard to resolve when the hand is small in a 640 × 360 frame. Third, the remaining errors are isolated single mistakes across unrelated categories, with no visible pattern.

These patterns point to targeted improvements rather than more data overall: additional clips for the months and numbers, and more hand detail, for example higher-resolution crops of the hands or finger-level features. Whether the month signs are truly similar in FSL should be confirmed by an FSL-knowledgeable reviewer.

## Progress, Discussions and Challenges

**Progress this phase**

In this phase the group tuned all three models with an equal budget, retrained and adopted the best configurations, evaluated the final models once on the test set, and ran the four experiments on performance, temporal information, robustness and efficiency.

**Discussions and decisions**

- **Tuning every model.** The first plan tuned only the Landmark-GRU. The group extended the search to all three models with the same number of trials each, so that a model does not win just because it received more tuning.

- **Choosing on validation only.** A tuned model replaces the default one only if it scores higher on validation. The test set plays no part in any choice.

- **Dropping the signer experiment.** The planned test on unseen signers and the comparison of split strategies were removed, because the dataset has no signer identities and comparing two splits of the same people does not show generalisation. Robustness to recording conditions took its place.

- **Four experiments were kept.** Test performance, temporal information, robustness and efficiency. The efficiency timing includes preprocessing, because the landmark model cannot run without the MediaPipe step.

**Challenges Encountered and Solutions**

Table 8. Challenges and how they were addressed

| **Challenge**                                                                                                                                       | **Solution**                                                                                                      |
|-----------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| The first robustness test kept six perturbed copies of all 426 test clips in memory (about 3 GB) and then copied them again, running out of memory. | Each perturbed clip is now written to disk and read back in small batches.                                        |
| With about four test clips per sign, one clip changes a sign's score considerably.                                                                  | The discussion relies on overall macro F1 and bootstrap intervals, and treats per-sign differences as hypotheses. |
| A small validation set and a best-of-eight choice can overstate the gain from tuning.                                                               | Final conclusions are based on the untouched test set, not on validation scores.                                  |
| The image models were still improving at their 30-epoch limit.                                                                                      | Noted as a limitation; longer training is listed as an improvement for future work.                               |

## References

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. Journal of Machine Learning Research, 13, 281–305.

Efron, B., & Tibshirani, R. J. (1993). An introduction to the bootstrap. Chapman & Hall.
