# Phase 5: SignAI Final Case Study Report

***Group 1· Narrative Report, Phase 5 of 5***

Alex Ablanque Jr · Leann Joy Budlong · Eumir Maling · Kathryn Leigh Martinito · Andrea Keavy Ocay · Kent Ormillada

## 1. Title and Background

**SignAI: A Deep Learning-Based Filipino Sign Language Recognition System Through Spatial and Temporal Gesture Analysis**

Filipino Sign Language (FSL) is the national sign language of the Philippines, with its own vocabulary and structure. Recognising it automatically needs a system built for FSL, because its signs differ from those of American Sign Language.

A sign is defined by hand shape and orientation and by movement, and it looks different across signers, cameras and lighting. Deep learning suits this problem because it learns these patterns from labelled examples: CNNs learn what hands look like in a frame, recurrent networks learn how features change over time, and hand-landmark detection supplies a compact description of hand pose.

High accuracy on a test set does not show that a system will work for new users, since a model can learn the recording setup instead of the sign. This study therefore measures accuracy together with robustness to changed recording conditions and with practical cost.

## 2. Objectives

1.  Build three recognition models for isolated FSL signs: a CNN on single frames, a CNN-LSTM on ordered frames, and a GRU on hand-landmark sequences.

2.  Compare their classification performance with macro F1 as the main metric.

3.  Test whether temporal information improves recognition (CNN against CNN-LSTM).

4.  Test whether hand landmarks match full-image models at lower cost (CNN-LSTM against Landmark-GRU).

5.  Measure robustness to lighting, noise, resolution and camera position, and compare model size and speed.

## 3. Methodology

**Dataset.** FSL-105 ([Tupal, 2023](https://doi.org/10.17632/48y2y99mb9.2), CC BY 4.0): 2,130 clips of about four seconds, 105 signs, about 20 clips per sign. The official train.csv and test.csv split was used, with a stratified validation set (about 15% of all clips) taken from the training clips. The test set was used once, after tuning. The dataset has no signer identities, so generalisation to unseen signers was not tested.

**Preprocessing.** Each video was shrunk to a longest side of 640 pixels and sampled at 32 evenly spaced frames. Sixteen of them, letterboxed to 160 × 160, serve the image models. MediaPipe found the hands in all 32 frames, and the landmarks became 132 numbers per frame: coordinates relative to the wrist and scaled by hand size, the wrist's position, and two presence flags. Training clips were augmented with brightness, contrast, shift and noise changes, and never flipped.

**Models**

**Table 1.** The three models

| **Model**    | **Input**                  | **Architecture**                                                      |
|--------------|----------------------------|-----------------------------------------------------------------------|
| CNN          | 16 frames                  | MobileNetV3-Small pretrained on ImageNet, scores averaged over frames |
| CNN-LSTM     | 16 frames, in order        | The same backbone, then an LSTM over the frame features               |
| Landmark-GRU | 32 × 132 landmark features | Projection layer, 2-layer bidirectional GRU, average and max pooling  |

**Training.** AdamW (Loshchilov & Hutter, 2019) with a cosine learning-rate schedule, cross-entropy with label smoothing 0.1, gradient clipping at 1.0, mixed precision, batch size 16, seed 42, implemented in PyTorch (Paszke et al., 2019) on one NVIDIA GeForce RTX 5060. The best epoch on validation macro F1 was kept, with early stopping. The final hyperparameters, including those adopted from tuning, are in Table 2.

**Table 2.** Final hyperparameters used for each model

| **Setting**             | **CNN**                    | **CNN-LSTM**          | **Landmark-GRU**                       |
|-------------------------|----------------------------|-----------------------|----------------------------------------|
| Learning rate           | 8.6 × 10⁻⁴                 | 8.6 × 10⁻⁴            | 3.0 × 10⁻³                             |
| Weight decay            | 5.5 × 10⁻⁴                 | 5.5 × 10⁻⁴            | 8.2 × 10⁻⁵                             |
| Model-specific setting  | 8 frames per training step | 512 LSTM hidden units | 256 hidden units, 1 layer, dropout 0.2 |
| Maximum epochs          | 30                         | 30                    | 120                                    |
| Early-stopping patience | 8                          | 8                     | 20                                     |
| Epochs run              | 30                         | 30                    | 84 (early stop)                        |

Settings shared by all models: batch size 16, label smoothing 0.1, dropout 0.3 in the image models, seed 42.

**Tuning.** Random search (Bergstra & Bengio, 2012) with 8 trials per model, ranked by validation macro F1 only. Each model's best configuration was retrained for the full schedule and adopted only if it beat the default on validation. The search covered learning rate and weight decay for every model, frames per training step for the CNN, LSTM size for the CNN-LSTM, and GRU size, layers and dropout for the Landmark-GRU. All three tuned configurations were adopted.

**Evaluation metrics.** Accuracy, macro precision, macro recall and macro F1 (the primary metric, since every sign counts equally), with 95% bootstrap intervals from 1,000 resamples of the test clips (Efron & Tibshirani, 1993) and a confusion matrix. Robustness was measured by re-scoring the same test clips after brightness, noise, resolution and shift changes, with hands detected again each time. Efficiency was measured by parameters, file size, training time and per-clip inference time including preprocessing.

## 4. Results and discussion

### 4.1 Training and tuning

Tuning improved all three models on validation, and every tuned configuration was adopted (Table 3). The image models each gained about 0.25, but several settings changed at once, so the gain cannot be credited to any single one. The Landmark-GRU's gain of 0.007 is smaller than the epoch-to-epoch fluctuation of its validation score, so its default and tuned versions should be regarded as performing similarly. The ranking was the same before and after tuning. Both adopted image models reached their best validation score in the last epochs of their 30-epoch runs, so they had not converged. Because the best of eight trials was chosen on a 320-clip validation set, these scores are slightly optimistic; the test results below are the reliable figures.

**Table 3.** Validation macro F1 before and after tuning

| **Model**    | **Default** | **Tuned** | **Change** |
|--------------|-------------|-----------|------------|
| CNN          | 0.619       | 0.882     | +0.263     |
| CNN-LSTM     | 0.570       | 0.820     | +0.250     |
| Landmark-GRU | 0.941       | 0.948     | +0.007     |

![Learning curves](images/phase5/media/image2.png)

**Figure 1.** Learning curves of the three default-setting runs (before tuning): training loss and validation loss (left axis) and validation macro F1 (dashed, right axis). The Landmark-GRU levels off near 0.94, while the CNN and CNN-LSTM were still rising at epoch 30. Validation loss lies below training loss in later epochs because the training loss includes label smoothing, augmentation and dropout.

### 4.2 Experiment 1: Classification performance

| **Model**    | **Accuracy** | **Macro F1** | **95% interval** | **Parameters (M)** | **End-to-end time (ms)** |
|--------------|--------------|--------------|------------------|--------------------|--------------------------|
| CNN          | 0.878        | 0.882        | 0.841–0.898      | 0.99M              | 10.68 ms                 |
| CNN-LSTM     | 0.843        | 0.834        | 0.793–0.849      | 3.21M              | 11.07 ms                 |
| Landmark-GRU | 0.939        | 0.941        | 0.909–0.954      | 0.93M              | 423.91 ms                |

Best value in each column in bold. Intervals are 95% bootstrap intervals over the test clips; each model was trained once.

The Landmark-GRU scored highest (macro F1 0.941). Its interval does not overlap the CNN's, so its lead of 0.059 is unlikely to be explained by test-sampling variability alone. Because each interval was computed separately and each model was trained with a single seed, this is evidence of a difference on this test set, not a formal significance test. The CNN and CNN-LSTM intervals overlap slightly (0.841 to 0.849), so the 0.048 gap between them is less certain. Each estimate sits near the top of its interval, probably because a resample can omit a sign from the true labels, which lowers macro F1, so the intervals should be read as approximate.

![Landmark-GRU confusion matrix](images/phase5/media/image3.png)

**Figure 2.** Confusion matrix of the Landmark-GRU on the test set (rows: true sign; columns: predicted sign; axis labels omitted because there are 105 signs). Most errors fall in one block of neighbouring classes, ids 23 to 41.

The Landmark-GRU misclassified about 26 of the 426 test clips. The errors are concentrated: most fall in class ids 23 to 41, which are the numbers FOUR to TEN and the twelve months, and the ten most frequent confusions account for 14 of them (Table 5).

**Table 5.** Most frequent confusions of the Landmark-GRU

| **True sign** | **Predicted as** | **Clips** | **Category**          |
|---------------|------------------|-----------|-----------------------|
| AUGUST        | SEPTEMBER        | 3         | Calendar              |
| DECEMBER      | NOVEMBER         | 2         | Calendar              |
| SEVEN         | FOUR             | 2         | Number                |
| OCTOBER       | SEPTEMBER        | 1         | Calendar              |
| SEPTEMBER     | AUGUST           | 1         | Calendar              |
| DECEMBER      | MAY              | 1         | Calendar              |
| UNCLE         | PARENTS          | 1         | Family                |
| UNCLE         | CHICKEN          | 1         | Family / Food         |
| MOTHER        | I'M FINE         | 1         | Family / Greeting     |
| BLIND         | WINE             | 1         | Relationships / Drink |

Most errors are between neighbouring months, which may share hand shapes or movements that the landmark features do not capture. SEVEN was predicted as FOUR twice, a plausible confusion when the hands occupy a small part of the frame. The remaining errors are isolated single confusions with no visible pattern. Each pair involves only one to three clips, so these patterns are suggestive, and an FSL-knowledgeable reviewer should confirm whether the month signs are truly similar.

### 4.3 Experiment 2: Does temporal information help?

Under the conditions of this study, adding an LSTM to model frame order did not help: the CNN-LSTM's macro F1 (0.834) was 0.048 below the CNN's (0.882). About 58 of the 105 signs fall in the bar around zero in Figure 3, and the negative tail is longer than the positive one, so temporal modelling did not give a broad improvement. The largest gains were for GOOD AFTERNOON (0.50 to 0.80), UNCLE (0.40 to 0.67) and APRIL (0.25 to 0.46). The largest losses were for JULY (0.67 to 0.00), JUNE (0.50 to 0.00), and FIVE and BLIND (both 1.00 to 0.40). With about four test clips per sign, these per-sign changes are hypotheses, not findings.

![Per-sign change in test F1](images/phase5/media/image1.png)

**Figure 3.** Per-sign change in test F1 from temporal modelling (CNN-LSTM minus CNN) across the 105 signs. The red line marks no change.

Several explanations are possible but were not tested: the adopted LSTM adds about 2.2 million parameters to learn from about 13 training clips per sign; the CNN-LSTM converged more slowly and had not converged by epoch 30; the CNN's random-frame training acts as extra augmentation; and averaging the LSTM's outputs over time may discard ordering information. The result therefore does not show that movement is unimportant for FSL. It shows that this CNN-LSTM did not beat frame averaging with this data and budget.

### 4.4 Experiment 3: Robustness to recording conditions

**Table 6.** Test macro F1 under each condition

| **Model**    | **Clean** | **Darker (×0.5)**  | **Brighter (×1.5)** | **Noise (σ = 15)** | **Low resolution (×0.4)** | **Shift (8%)**     |
|--------------|-----------|--------------------|---------------------|--------------------|---------------------------|--------------------|
| CNN          | 0.882     | 0.826 (−0.056)     | 0.836 (−0.046)      | 0.887 (+0.005)     | 0.856 (−0.025)            | 0.747 (−0.134)     |
| CNN-LSTM     | 0.834     | 0.699 (−0.135)     | 0.825 (−0.009)      | 0.852 (+0.018)     | 0.829 (−0.005)            | 0.690 (−0.144)     |
| Landmark-GRU | **0.941** | **0.935 (−0.006)** | **0.905 (−0.036)**  | 0.923 (−0.018)     | **0.931 (−0.010)**        | **0.930 (−0.010)** |

Best value in each column in bold. The clean column matches the Experiment 1 scores, confirming that the perturbation pipeline behaves like the main evaluation.

![Change in macro F1 under perturbation](images/phase5/media/image4.png)

**Figure 4.** Change in test macro F1 from the clean score under each perturbation (negative means the model got worse).

The Landmark-GRU lost at most 0.036 (brightening), while the image models lost up to 0.134 (CNN) and 0.144 (CNN-LSTM), both under the shift. The Landmark-GRU barely changed under the shift (−0.010), which fits its wrist-relative features, since a shift alters only the two wrist-position values. Darkening hurt the CNN-LSTM far more than the CNN (−0.135 against −0.056), but this experiment does not show why. The small gains under noise are not real improvements: letterboxing reduces the added noise, and the changes correspond to a few clips, well within the test-set intervals.

This comparison has limits. The perturbations change image quality and camera position on the same clips, so they do not test new signers, backgrounds or physical cameras. The low-resolution and noise perturbations were weak for the image models, because preprocessing already shrinks the frames to a quarter of their original size. Each perturbation was run at one setting, and hand-detection rates under perturbation were not recorded. The comparison is most informative for brightness and shift.

### 4.5 Experiment 4: Computational efficiency

**Table 7.** Model size and per-clip speed

| **Model**    | **Parameters (M)** | **File size (MB)** | **Training time (min)** | **Model, GPU (ms)** | **Model, CPU (ms)** | **Preprocessing (ms)** | **End to end (ms)** |
|--------------|--------------------|--------------------|-------------------------|---------------------|---------------------|------------------------|---------------------|
| CNN          | 0.99               | 3.90               | 7.2                     | 6.55                | 14.43               | **4.13**               | **10.68**           |
| CNN-LSTM     | 3.21               | 12.39              | 12.0                    | 6.94                | 15.00               | **4.13**               | 11.07               |
| Landmark-GRU | **0.93**           | **3.56**           | **2.1**                 | **2.49**            | **3.45**            | 421.42                 | 423.91              |

Best value in each column in bold. Video decoding is excluded because it is the same for every model. Peak inference memory was similar for all three (60 to 67 MB).

![Accuracy versus end-to-end speed](images/phase5/media/image5.png)

**Figure 5.** Test macro F1 against end-to-end latency per clip (log scale); marker area grows with parameter count. No model is best on both axes.

The ranking depends on what is measured. As a network, the Landmark-GRU is the cheapest: smallest, fastest to train, and about four times faster than the image models on a CPU. As a full pipeline it is the slowest, because MediaPipe must process all 32 frames, taking 421 ms per clip against about 4 ms of letterboxing for the image models, which makes the landmark pipeline roughly 40 times slower per clip in this measurement. In a live application, landmarks could be extracted as frames arrive, which works out to roughly 13 ms per frame by simple division. That is an arithmetic estimate, not a measured latency. The preprocessing time comes from one clip averaged over three runs, and the end-to-end figure combines CPU and GPU timings.

### 4.6 Answers to the research questions

**Does temporal information help?** Not in this study. The CNN-LSTM scored 0.048 below the CNN, with slightly overlapping intervals. Because the comparison is not a pure ablation and neither image model had converged, this does not show that temporal information is unimportant for FSL.

**Are landmarks competitive and cheaper?** Yes for accuracy and model cost, no for end-to-end cost. The Landmark-GRU scored 0.941 against 0.882 for the CNN and 0.834 for the CNN-LSTM, with under a third of the CNN-LSTM's parameters. Once MediaPipe preprocessing is included, its pipeline was about 40 times slower per clip. Two explanations for its strong score were not tested: wrist-relative features leave less irrelevant variation to learn from about 13 clips per sign, and the frames where hands are detected may carry most of the information, despite the 34.65% average detection rate.

**How did the models cope with changed recording conditions?** The Landmark-GRU was the most robust: no perturbation reduced its macro F1 by more than 0.036, whereas the image models lost up to 0.144, mainly under a camera shift. This holds only for the conditions tested (see the limits in 4.4).

**Which model suits a webcam application, and why?** The Landmark-GRU is the strongest candidate on accuracy and robustness, and the clip-level delay of about 0.4 s would probably be acceptable for a record-then-recognize interface, although it was not tested with users. Its per-frame cost (about 13 ms by arithmetic estimate) may also allow live use, but real-time latency was not measured. The CNN is the alternative where speed matters most: it is about 40 times faster per clip but 0.059 lower in macro F1 and sensitive to camera shifts. Performance on new signers, rooms and cameras is unknown for every model.

**Table 8.** Summary of the three models

|                                 | **Landmark-GRU**           | **CNN**                | **CNN-LSTM**           |
|---------------------------------|----------------------------|------------------------|------------------------|
| Test macro F1 (95% interval)    | **0.941 (0.909 to 0.954)** | 0.882 (0.841 to 0.898) | 0.834 (0.793 to 0.849) |
| Largest drop under perturbation | **0.036 (brighter)**       | 0.134 (shift)          | 0.144 (shift)          |
| Parameters                      | **0.93 M**                 | 0.99 M                 | 3.21 M                 |
| End-to-end time per clip        | 423.9 ms                   | **10.7 ms**            | 11.1 ms                |

### 4.7 Challenges

- **Few clips per sign.** With about 13 training clips per sign, overfitting was a constant concern. The group used augmentation, dropout, weight decay, label smoothing and early stopping, and about four test clips per sign meant that per-sign results could not be relied on.

- **Missed hand detections.** MediaPipe found a hand in only 34.65% of sampled frames, and newer MediaPipe releases removed the interface the first code used. Missing hands are filled with zeros and flagged, which does not restore lost information.

- **Long training times.** The CNN-LSTM took 12.0 minutes to train, and both image models had still not converged after 30 epochs.

- **Memory limits.** The first robustness test kept six perturbed copies of the test set in memory and ran out of memory, so the perturbed clips are now written to disk and read in small batches.

- **Keeping claims within the evidence.** Tuning changed several settings at once, the temporal comparison differed in more than one factor, and two perturbations were weakened by preprocessing. The group checked each interpretation against what the code actually measured.

### 4.8 Possible improvements and limitations

**Possible improvements.** Record or obtain data with signer identities for a true unseen-signer evaluation; repeat training with several random seeds and compare models with a paired bootstrap; run controlled ablations of the CNN-LSTM (LSTM size, frame sampling, training length); record hand-detection rates under each perturbation and add stronger perturbations; measure real-time latency on the target device; add body and face landmarks for non-manual signals; and collect more clips for the months and numbers. Video-specific models such as 3D CNNs or video transformers are another direction.

**Limitations.**

- The dataset has no signer identities, so unseen-signer performance is unknown and the official split may place the same people in training and test.

- 39 clips belong to exact-duplicate groups, and the group did not check whether any duplicate crosses the train/test boundary. If some do, all three test scores are slightly inflated.

- Each model was trained once with one seed, so the intervals reflect test-sampling uncertainty only, not training variability.

- With about four test clips per sign, per-sign results and individual confusions are not reliable.

- The CNN and CNN-LSTM comparison is not a pure ablation, and the image models had not converged.

- Robustness tests cover image quality and camera position at single settings, not new signers, backgrounds or cameras.

- Preprocessing time was measured on one clip, and the end-to-end time combines CPU and GPU measurements.

- Only isolated signs were studied, with no sentences, continuous signing, or facial expression.

## 5. Conclusion and reflection

**Key findings.** On FSL-105, a bidirectional GRU on MediaPipe hand landmarks recognised 105 isolated signs with a test macro F1 of 0.941 (95% interval 0.909 to 0.954). That is higher than a frame-based MobileNetV3-Small CNN (0.882; 0.841 to 0.898) and a CNN-LSTM (0.834; 0.793 to 0.849). The Landmark-GRU's interval does not overlap the CNN's, so its lead over the CNN is supported on this test set, while the CNN and CNN-LSTM intervals overlap slightly. It was also the most robust model and the smallest network, but its full pipeline was the slowest because of hand detection. Under the same training budget, adding an LSTM to the CNN did not improve recognition. These findings hold for one dataset recorded in a single setting and do not extend to unseen signers.

**Lessons learned.** The most important lesson was the difference between a result and a supported conclusion. Keeping the test set untouched, tuning every model with the same budget, and reporting confidence intervals made the comparison fair. Writing the interpretations showed how easily an explanation can go beyond the evidence, and checking each claim against what the code measured changed several of the group's first interpretations. The dataset audit also mattered: finding no signer identities early meant the group never planned a claim the data could not support. Finally, the landmark model's strong performance despite a low detection rate showed that assumptions about a preprocessing step should be tested, not taken for granted. With only about 20 clips per sign, the amount of data limits what can be concluded.

**Real-world impact.** An FSL recognition tool could help Deaf Filipinos, FSL learners, and hearing family members or colleagues who are starting to learn the language, for example as a practice aid that shows whether a sign was recognised. Reaching real use would need much more than this study provides: many more signers and recording settings, a larger vocabulary, continuous signing, measured real-time performance on ordinary devices, and review by FSL-knowledgeable members of the Deaf community.

**Limits of this work.** The study covers isolated signs from one dataset with no signer identities. It does not show performance for unseen signers, other cameras or continuous signing, and a recognition tool of this kind should not replace human interpreters.

**Responsible use.** Any new recordings require informed consent from the signers, and an FSL-knowledgeable reviewer should verify the signs and labels.

## 6. References and code repository

**Code repository and report:** **GitHub repository: \[add link\] · Jupyter Book page: \[add link\]**

### Interactive demo 

SignSpeak FSL Recognition on Hugging Face Spaces: [https://huggingface.co/spaces/AlexRawr/SignSpeak-FSL-Recognition](https://huggingface.co/spaces/AlexRawr/SignSpeak-FSL-Recognition)

### Dataset

> Tupal, I. J. (2023). *FSL-105: A dataset for recognizing 105 Filipino sign language videos* (Version 2) \[Data set\]. Mendeley Data. https://doi.org/10.17632/48y2y99mb9.2

### Methods and tools

> Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.
>
> Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1724–1734. https://doi.org/10.3115/v1/D14-1179
>
> Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *2009 IEEE Conference on Computer Vision and Pattern Recognition*, 248–255. https://doi.org/10.1109/CVPR.2009.5206848
>
> Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
>
> Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
>
> Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019). Searching for MobileNetV3. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 1314–1324.
>
> Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*. arXiv:1711.05101.
>
> Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). MediaPipe: A framework for building perception pipelines. arXiv:1906.08172. https://arxiv.org/abs/1906.08172
>
> Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems, 32*, 8024–8035.

## Progress, Discussions and Challenges

### Progress this phase

- Combined the full pipeline into one notebook for the Jupyter Book page, with explanations of each step, metric and concept.

- Checked the dataset, MobileNetV3 and MediaPipe citations against their official pages and completed the reference list.

- Drafted the final report structure.

### Discussions and Decisions

- **Honest limits.** The report states that there are no signer identities, that results come from one random seed, and that the test set is small, instead of claiming more than the experiments show.

- **Structure.** The report follows the six required components, with results copied from the notebook so that every number can be traced to its source.

- **Citing MediaPipe.** The group cited the arXiv version of the MediaPipe paper, since it matches the title used throughout the project.

### Challenges Encountered

- Explaining results fairly when the test set holds only about four clips per sign and the dataset cannot show performance on new signers.

- Fitting the whole project, from data to results, into a 7 to 10 minute talk.
