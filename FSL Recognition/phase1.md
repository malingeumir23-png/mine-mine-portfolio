# Project Proposal

***Group 1· Narrative Report, Phase 1 of 5***

Alex Ablanque Jr · Leann Joy Budlong · Eumir Maling · Kathryn Leigh Martinito · Andrea Keavy Ocay · Kent Ormillada

## Project Title and Background

The group proposed the title ***Sign Speak: A Deep Learning-Based Filipino Sign Language Recognition System Through Spatial and Temporal Gesture Analysis*.**

Communication remains a challenge for many Deaf Filipinos, particularly in situations where the people around them have limited knowledge of Filipino Sign Language (FSL) (Commission on Human Rights \[CHR\], 2026). Republic Act No. 11106, also known as the Filipino Sign Language Act of 2018, recognizes FSL as the national sign language of the Filipino Deaf community (Republic Act No. 11106, 2018). Despite this recognition, the CHR's 2025 situation report highlights continuing challenges, including a shortage of qualified interpreters and limited accessibility support. Automatic sign recognition is one technology that could support FSL learning and communication, although it cannot replace qualified interpreters.

FSL has its own vocabulary and grammar, so a recognizer trained on American Sign Language cannot simply be reused. A sign is defined by the shape and orientation of the hands and by how they move, and the same sign looks different from one signer, camera or lighting condition to the next. Writing rules by hand for all of this variation is impractical. This study therefore treats FSL recognition as a learning problem: a model is shown labelled video clips of isolated signs and learns which visual patterns separate one sign from another.

Three kinds of models were considered. Convolutional neural networks (CNNs) learn the appearance of the hands in each frame, recurrent networks such as the LSTM and GRU learn how features change across frames, and hand-landmark detection represents each hand by the positions of 21 points. Since high accuracy on a test set does not guarantee that a model will work in new conditions, the project will evaluate robustness to changed recording conditions alongside accuracy.

## Objectives and Research Questions

The study aims to compare three approaches to recognizing isolated FSL signs under the same data, split, metrics and tuning effort. Its objectives are to:

**Objectives**

1.  Build and train three recognition models: a CNN on single frames, a CNN-LSTM on ordered frames, and a GRU on hand-landmark sequences.

2.  Compare their classification performance, using macro F1 as the main metric.

3.  Measure how performance changes when lighting, image noise, resolution and camera position change.

4.  Compare model size, training time and inference speed, to judge which approach suits a webcam application.

**Research questions**

1.  Does temporal information improve recognition compared with analysing individual frames?

2.  Can hand-landmark sequences match full-image models at lower computational cost?

3.  How well do the models cope with changed recording conditions?

The contribution is the controlled comparison and the robustness and efficiency analysis. It is not a new webcam classifier, since earlier work has already applied MediaPipe with recurrent networks to FSL.

## Proposed Approach

The project uses the FSL-105 dataset ([Tupal, 2023](https://doi.org/10.17632/48y2y99mb9.2), CC BY 4.0). It holds 2,130 clips of about four seconds each, covering 105 signs with about 20 clips per sign. The published train.csv and test.csv define the official split, and a validation set is taken from the training clips.

| **Model**               | **Input**                             | **Question it answers**                        |
|-------------------------|---------------------------------------|------------------------------------------------|
| CNN (MobileNetV3-Small) | 16 sampled frames, scores averaged    | How far does hand shape alone get us?          |
| CNN-LSTM                | The same 16 frames, in order          | Does movement over time help?                  |
| Landmark-GRU            | 32 frames of MediaPipe hand landmarks | Are compact landmarks competitive and cheaper? |

**Evaluation.** The models will be evaluated on the held-out test clips using accuracy, macro precision, macro recall and macro F1, with bootstrap confidence intervals and a confusion matrix. Robustness will be assessed by re-scoring the same test clips after darkening, brightening, adding noise, lowering the resolution and shifting the image. Efficiency will be measured through parameter count, model file size, training time and per-clip inference time.

**Scope.** The project covers isolated signs only. It excludes sentence translation, continuous signing, and facial expressions.

**Known limitations.** The dataset provides no signer identities, so the study cannot claim to test recognition of unseen signers.

## Progress, discussions and challenges

**Progress this phase**

- Drafted the Sign Speak research proposal, including the title, background, objectives and scope.

- Reviewed existing FSL recognition work, including the FSL-105 study and a 2025 system that used MediaPipe with a GRU on 26 transactional signs.

- Chose FSL-105 as the dataset, chose the three models to compare, and planned experiments on accuracy, temporal information, robustness and efficiency.

**Discussions and decisions**

- **Reframing the contribution.** The literature review showed that MediaPipe with recurrent networks had already been applied to FSL. The group therefore presented the project as a controlled comparison of three approaches, with robustness and efficiency analysis, rather than as another webcam classifier.

- **Scope.** The project covers isolated signs only. Sentence translation and continuous signing were left out to keep the project feasible.

- **Main metric.** Macro F1, because each sign has only about 20 clips and accuracy alone can hide weak signs.

- **Honest claims.** The group decided not to claim recognition of unseen signers unless signer identities could be verified.

**Challenges encountered**

- Showing a distinct contribution when similar methods had already been used on FSL data. This was handled by the reframing above.

- Very little data per sign, about 20 clips, which limits how much can be concluded.

- The published dataset information does not show whether its train and test split separates signers, so the group planned to state this as a limitation.

## Plan for the remaining phases

| **Phase** | **Deliverable**                      | **Planned work**                                                                                        |
|-----------|--------------------------------------|---------------------------------------------------------------------------------------------------------|
| 2         | Data collection and preprocessing    | Audit the dataset, build the train, validation and test partitions, extract frames and hand landmarks   |
| 3         | Model design and initial experiments | Build and train the CNN, CNN-LSTM and Landmark-GRU with default settings                                |
| 4         | Results, tuning and discussion       | Tune each model with an equal budget, evaluate on the test set, run the robustness and efficiency tests |
| 5         | Final report and presentation        | Compile the report on the Jupyter Book page and present the findings in 7 to 10 minutes                 |

## References

Cardano, A., Columna, F. R., & Villaverde, J. (2025). Development of transactional Filipino Sign Language recognition system using MediaPipe and gated recurrent units. Engineering Proceedings, 134(1), Article 47. [https://www.mdpi.com/2673-4591/134/1/47](https://www.mdpi.com/2673-4591/134/1/47)

Republic Act No. 11106. (2018). An act declaring the Filipino Sign Language as the national sign language of the Filipino deaf and the official sign language of government in all transactions involving the deaf, and mandating its use in schools, broadcast media, and workplaces. [https://ldr.senate.gov.ph/legislative-issuance/republic-act-no-11106](https://ldr.senate.gov.ph/legislative-issuance/republic-act-no-11106)

Tupal, I. J. (2023a). FSL-105: A dataset for recognizing 105 Filipino sign language videos (Version 2) \[Data set\]. Mendeley Data. [https://doi.org/10.17632/48y2y99mb9.2](https://doi.org/10.17632/48y2y99mb9.2)

Tupal, I. J. L. (2023b). Recognizing Filipino sign language video sequences using deep learning techniques \[Master's thesis, De La Salle University\]. Animo Repository. [https://animorepository.dlsu.edu.ph/etdm_ece/25](https://animorepository.dlsu.edu.ph/etdm_ece/25)
