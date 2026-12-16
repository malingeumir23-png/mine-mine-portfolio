# Model Design and Initial Experiment

***Group 1· Narrative Report, Phase 3 of 5***

Alex Ablanque Jr · Leann Joy Budlong · Eumir Maling · Kathryn Leigh Martinito · Andrea Keavy Ocay · Kent Ormillada

## Development Environment and Tools

Phase 3 of Sign Speak: A Deep Learning-Based Filipino Sign Language Recognition System Through Spatial and Temporal Gesture Analysis focused on implementing the three proposed models. The original Jupyter notebook used Python, PyTorch 2.15.0+cu132 and torchvision 0.29.2+cu132. Its hardware check recorded an NVIDIA GeForce RTX 5060 with 8.5 GB of GPU memory. CUDA and automatic mixed precision were enabled for training.

Table 1. Development tools and their purposes

| **Tool**              | **Purpose**                                                     |
|-----------------------|-----------------------------------------------------------------|
| PyTorch / torchvision | Model implementation, training and pretrained MobileNetV3-Small |
| OpenCV / MediaPipe    | Video decoding, frame preparation and hand landmark extraction  |
| NumPy / Pandas        | Feature arrays, metadata and experiment records                 |
| Scikit-learn          | Data partitioning and classification metrics                    |
| Matplotlib / Seaborn  | Learning curves and visualisation                               |

## Overall System Architecture

The group used FSL-105 (Tupal, 2023), containing 2,130 clips of 105 isolated signs. The official partition was retained, with 1,384 training clips, 320 validation clips and 426 test clips. The pipeline converts each video into fixed-size RGB frames and landmark features, stores them in a cache, and supplies the appropriate representation to each model.

Table 2. Model inputs and processing paths

| **Model**    | **Input per clip**         | **Processing path**                                            |
|--------------|----------------------------|----------------------------------------------------------------|
| CNN          | 16 RGB frames (160 × 160)  | MobileNetV3-Small → frame scores → mean                        |
| CNN-LSTM     | Same 16 ordered frames     | MobileNetV3-Small → LSTM → mean pooling → classifier           |
| Landmark-GRU | 32 × 132 landmark features | Projection → bidirectional GRU → mean/max pooling → classifier |

Each model produces scores for the same 105 classes. The planned online recognition workflow uses webcam or uploaded clips and displays predicted labels and confidence scores; application deployment is not part of this phase’s initial training experiments.

## CNN Model Development

The CNN was implemented as the spatial baseline. ImageNet-pretrained MobileNetV3-Small extracts a 576-dimensional feature vector per frame. A dropout layer (0.3) and linear classifier produce class scores, which are averaged across frames. The default model randomly selects four frames per training step and uses all 16 for evaluation. It has 987,593 parameters and does not explicitly model frame order.

## CNN-LSTM Model Development

The CNN-LSTM uses the same pretrained feature extractor but retains the order of the 16 frame feature vectors. A single LSTM layer with 256 hidden units processes the sequence, and the mean of its outputs passes through dropout (0.3) and a linear classifier. The default architecture has 1,808,009 parameters. It was designed to investigate whether temporal modelling improves recognition compared with the spatial baseline.

## Landmark-GRU Model Development

The Landmark-GRU uses 32 sampled frames rather than full RGB images. MediaPipe identifies up to 21 points for each hand. Wrist-relative coordinates are scaled by hand size, and wrist x-y positions and two hand-presence indicators are retained, producing 132 features per frame. Missing hands are represented by zeros and presence indicators.

The default architecture projects these features to 128 dimensions using a linear layer, layer normalisation, GELU and dropout. A two-layer bidirectional GRU with 128 hidden units analyses the sequence in both directions. Mean and maximum pooling are concatenated before dropout and classification. It has 565,737 parameters, the fewest of the three initial architectures.

## Training Configuration and Hyperparameters

All models use seed 42, batch size 16, AdamW, weight decay of 0.0001, cross-entropy with label smoothing of 0.1, cosine learning-rate scheduling and gradient clipping at 1.0. Training augmentation includes brightness, contrast, translation and noise for RGB frames, and coordinate jitter for landmarks. Horizontal flipping is not used.

Table 3. Initial training configurations and hyperparameters

| **Initial setting**     | **CNN**           | **CNN-LSTM**     | **Landmark-GRU**           |
|-------------------------|-------------------|------------------|----------------------------|
| Learning rate           | 0.0003            | 0.0003           | 0.001                      |
| Maximum epochs          | 30                | 30               | 120                        |
| Early stopping patience | 8                 | 8                | 20                         |
| Dropout                 | 0.3               | 0.3              | 0.3                        |
| Model-specific setting  | 4 frames per step | 256 hidden units | 128 hidden units; 2 layers |

The same training and validation partitions are used for all models. Checkpoints are selected by the highest validation macro F1, which gives equal weight to each class, rather than training accuracy.

## Model Training and Validation

During training, the notebook records training loss, validation loss, validation accuracy and macro F1 after every epoch. Early stopping prevents further training when validation macro F1 no longer improves within the specified patience. The original notebook loaded the saved baseline checkpoints and recorded the following results.

Table 4. Initial model training and validation results

| **Model**    | **Best validation macro F1** | **Parameters** | **Epochs run** | **Training time** |
|--------------|------------------------------|----------------|----------------|-------------------|
| CNN          | 0.619                        | 987,593        | 30             | 4.8 min           |
| CNN-LSTM     | 0.570                        | 1,808,009      | 30             | 12.2 min          |
| Landmark-GRU | 0.941                        | 565,737        | 43             | 1.0 min           |

Landmark-GRU obtained the highest initial validation macro F1 and the shortest recorded training duration. CNN performed better than CNN-LSTM under the default settings. The recorded durations refer to model training, not total data preparation or deployment time. These validation results are preliminary and should not be treated as final test accuracy.

![Baseline learning curves](images/phase3/media/image1.png)

*Figure 1. Original baseline learning curves: training loss, validation loss and validation macro F1.*

## Hyperparameter Tuning

The original notebook implements random search with a configured budget of eight trials per architecture. The search varies learning rate and weight decay for every model, frames per training step for CNN, hidden size for CNN-LSTM, and hidden size, layer count and dropout for Landmark-GRU. Saved tuning results were loaded, and the highest-ranked configuration for each architecture was retrained using its full training schedule. The test set was not used for selection.

Table 5. Hyperparameter random-search ranges

| **Search variable**  | **CNN**         | **CNN-LSTM**    | **Landmark-GRU**        |
|----------------------|-----------------|-----------------|-------------------------|
| Learning rate        | 0.0001–0.001585 | 0.0001–0.001585 | 0.000501–0.005012       |
| Weight decay         | 0.00001–0.001   | 0.00001–0.001   | 0.00001–0.001           |
| Frames per step      | 2, 4, 8         | —               | —                       |
| Hidden units         | —               | 128, 256, 512   | 64, 128, 256            |
| GRU layers / dropout | —               | —               | 1, 2, 3 / 0.2, 0.3, 0.5 |

Table 6. Selected hyperparameters and tuned validation results

| **Model**    | **Selected settings (rounded)**                                   | **Default → tuned validation macro F1** |
|--------------|-------------------------------------------------------------------|-----------------------------------------|
| CNN          | LR 0.000859; WD 0.000550; 8 frames/step                           | 0.619 → 0.882                           |
| CNN-LSTM     | LR 0.000859; WD 0.000550; 512 hidden units                        | 0.570 → 0.820                           |
| Landmark-GRU | LR 0.002980; WD 0.0000817; 256 hidden units; 1 layer; dropout 0.2 | 0.941 → 0.948                           |

All three retrained configurations improved on their default validation scores and were adopted. The full trial records were loaded from saved files; the notebook output confirms the winning settings and retraining results, rather than displaying each individual trial. Final held-out testing, robustness and efficiency analysis are reserved for Phase 4.

## Progress, discussions, and challenges

### Activities and Accomplishments

- Implemented the three original deep learning architectures and connected them to the cached RGB and landmark inputs.

- Trained the initial configurations, saved checkpoints and recorded the learning curves and validation results.

- Compared the initial models using the same data partitions and primary evaluation metric.

- Configured random-search tuning, retrained the selected settings and retained the improved validation checkpoints for final evaluation.

## Challenges and Solutions

Table 7**.** Challenges and how they were addressed.

| **Challenge**                                                                                                                              | **Solution**                                                                                                                                 |
|--------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| Limited data per sign. With about 20 clips per class, overfitting remains a concern.                                                       | The training procedure uses augmentation, dropout, weight decay, label smoothing and validation-based early stopping.                        |
| Computational demand. The image-based models, especially CNN-LSTM, required more training time.                                            | Transfer learning, CUDA mixed precision, feature caches and saved checkpoints helped manage the cost.                                        |
| Incomplete hand detection. The preprocessing audit recorded an average hand detection rate of 34.65%, with 2,014 of 2,130 clips below 50%. | Missing hands are encoded as zeros with presence indicators; this does not restore lost information.                                         |
| Dataset limitations. The original audit flagged 39 recordings as exact duplicates, and signer identities were unavailable.                 | The original partition was retained, so the report does not claim that the models generalise to unseen signers.                              |
| Unequal default performance. CNN-LSTM initially scored lower than CNN.                                                                     | Random search was configured for each model rather than tuning only the strongest one; the final comparison still requires held-out testing. |

## Phase Reflection

This phase showed that a more complex model does not necessarily perform better. The Landmark-GRU achieved the strongest initial validation result despite having fewer parameters, while the two image-based models benefited more from tuning. The group retained all three architectures because each represents a different way of learning visual and temporal information.

The results also reinforced the importance of a consistent evaluation process. Validation was used for model selection, while the test clips were reserved for the next phase. The group will proceed with final test evaluation, recording-condition robustness and efficiency comparison in Phase 4, followed by the final report and presentation in Phase 5.

## References

Tupal, I. J. (2023). FSL-105: A dataset for recognizing 105 Filipino sign language videos (Version 2) \[Data set\]. Mendeley Data. [https://doi.org/10.17632/48y2y99mb9.2](https://doi.org/10.17632/48y2y99mb9.2)
