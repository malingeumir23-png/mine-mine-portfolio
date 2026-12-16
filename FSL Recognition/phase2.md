# Data Collection and Preprocessing

***Group 1· Narrative Report, Phase 2 of 5***

Alex Ablanque Jr · Leann Joy Budlong · Eumir Maling · Kathryn Leigh Martinito · Andrea Keavy Ocay · Kent Ormillada

## Dataset and Data Collection

The group selected FSL-105 (Tupal, 2023) as the dataset for this project. It was chosen because it is one of the few publicly available video datasets of Filipino Sign Language, its labels were reviewed by an FSL expert, and it is released under a CC BY 4.0 license that permits academic use with attribution. Because the dataset already existed, the group did not record new videos.

FSL-105 contains 2,130 video clips covering 105 signs in 10 categories, such as greetings, numbers, family members, colours and drinks. According to the dataset description, the signs were performed by adult Deaf FSL signers against a plain blue background, recorded on an iPhone SE (2020) and compressed to 640 × 360 pixels. The dataset is distributed as four files.

**Table 1.** Files in the FSL-105 release

| **File**   | **Contents**                                                 |
|------------|--------------------------------------------------------------|
| clips.zip  | The videos, stored as clips/\<class id\>/\<clip number\>.MOV |
| train.csv  | The clips in the official training set                       |
| test.csv   | The clips in the official test set                           |
| labels.csv | The sign name for each class id (0 to 104)                   |

The group wrote a loader that extracts the clips once, reads the three CSV files and builds a single table with one row per video, recording its path, class and official split. All 2,130 clips on disk were matched to either the training or the test list, with none left unmatched.

## Exploratory Data Analysis

The recordings are highly uniform. Every clip is 640 × 360 pixels at 60 frames per second and lasts between 4.03 and 4.10 seconds (242 to 246 frames). A visual check of sample clips showed the same plain blue background, front-facing upper-body view and even lighting throughout.

The classes are nearly balanced. Of the 105 signs, 76 have exactly 20 clips, 21 have 21 clips and 6 have 22, while only two signs fall below 20: class 31 with 19 clips and class 56 with 18 (Figure 1). Because no sign is heavily over- or under-represented, the group did not apply class weighting or resampling.

![Number of clips per sign and clip duration](images/phase2/media/image1.png)

*Figure 1. Number of clips per sign (left) and clip duration in seconds (right)*

This uniformity makes the dataset clean to work with, but it also means that the models will see only one recording setup. Performance measured on this dataset may therefore not carry over to other backgrounds, cameras or lighting conditions.

## Dataset Quality Assessment

Before any modelling, the group checked the data for problems that could distort later results.

Table 2. Dataset quality checks

| **Check**                        | **Why it matters**                                            | **Finding**                                                                                |
|----------------------------------|---------------------------------------------------------------|--------------------------------------------------------------------------------------------|
| Videos that cannot be opened     | Broken files would crash or silently drop out of training     | None (0 of 2,130)                                                                          |
| Resolution, frame rate, duration | Decides how the clips are resized and sampled                 | All clips are 640 × 360 at 60 fps; 4.03 to 4.10 s long (mean 4.06 s), or 242 to 246 frames |
| Exact duplicate files            | Duplicates across train and test would inflate the test score | 39 clips belong to exact-duplicate groups                                                  |
| Near-duplicate clips             | Similar clips with different labels suggest a labelling error | 3,082 pairs flagged, 2,279 of them with different labels                                   |
| Clips per sign                   | Unequal classes bias the model toward common signs            | Smallest 18 (GRANDFATHER); largest 22 (6 signs)                                            |
| Signer or session IDs            | Needed to claim tests on unseen signers                       | Not available                                                                              |
| Official split balance           | A skewed test set gives a misleading score                    | All 105 signs appear in both the training and test sets                                    |

The near-duplicate check compares an 8 × 8 thumbnail of each clip's middle frame. Because every clip shares the same background and framing, clips of different signs look alike at that size, so the flagged pairs were treated as a prompt for inspection rather than as evidence of mislabelling. The group decided to keep the 39 exact duplicates instead of removing them, but has not yet checked whether any of them fall on both sides of the train/test split.

The most important finding is the absence of signer identities. The official split may place the same people in both the training and test sets, so the final report will not claim that the models were tested on unseen signers.

## Data Partitioning

The official test set was kept as published. A stratified validation set of 320 clips (15% of all clips) was drawn from the training clips, and all three models will share these partitions. The test set takes no part in training, early stopping or tuning.

Table 3. Data partitions (all 105 signs in each set)

| **Set**    | **Purpose**                                                | **Clips** | **Clips per sign (approx.)** |
|------------|------------------------------------------------------------|-----------|------------------------------|
| Training   | The model learns from these clips                          | 1,384     | 13                           |
| Validation | Chooses the best epoch and the best settings during tuning | 320       | 3                            |
| Test       | Final score, used once at the end                          | 426       | 4                            |

All 105 signs are present in each set. The small number of validation and test clips per sign means that scores for individual signs will be unstable, so later phases will rely on macro F1 across all signs.

## Video Frame Extraction and Preprocessing

Each video is converted once into two saved inputs, so training never has to decode a video again.

| **Input**                                   | **Shape**                 | **Used by**      |
|---------------------------------------------|---------------------------|------------------|
| RGB frames, letterboxed to 160 × 160 pixels | 16 frames × 160 × 160 × 3 | CNN and CNN-LSTM |
| Hand-landmark features                      | 32 frames × 132 numbers   | Landmark-GRU     |

**Steps for every clip**

1.  Decode the video and shrink it so its longest side is at most 640 pixels, which speeds up hand detection.

2.  Sample 32 frames evenly across the clip, so each sample covers the whole sign whatever the clip's length. Every second frame (16 in total) goes to the image models.

3.  Letterbox the frames: shrink to fit and pad with black, so hands are not stretched.

4.  Detect the hands in all 32 frames with MediaPipe, which returns 21 points per hand.

5.  Convert the landmarks into features and save everything in one file per clip.

**Hand Landmark features.** MediaPipe (Lugaresi et al., 2019) located up to two hands in all 32 sampled frames, returning 21 points per hand. Each hand's points were measured relative to its wrist and divided by the hand's size (the largest wrist-to-point distance), giving 63 values that do not depend on where the signer stands or how large the hands appear. Two values for the wrist's position keep the hand's movement visible, and two flags mark whether each hand was found. This gives 2 × (63 + 2) + 2 = 132 values per frame, with zeros for a missing hand, and a 32 × 132 input per clip for the Landmark-GRU.

At least one hand was detected in 34.65% of sampled frames on average, and 2,014 of the 2,130 clips fell below 50% (Figure 2). Even the lowest signs (ORANGE, HARD OF HEARING, FIVE, RED, ONE, WHEELCHAIR PERSON, YELLOW and LIGHT) averaged 25% to 29%. Part of the gap is expected, since signers start and end with their hands lowered, but it remains a risk for the Landmark-GRU, which sees only the landmarks.

![Hand-detection rate per clip](images/phase2/media/image2.png)

*Figure 2. Hand-detection rate per clip: the fraction of the 32 sampled frames with at least one detected hand.*

**Augmentation (training clips only).** With about 13 training clips per sign, the models could easily memorise the data, so each training clip is changed slightly every time it is used. Validation and test clips are never augmented.

Table 4. Augmentation applied to the training clips

| **Input**    | **Augmentation**                                  | **Variation it simulates** |
|--------------|---------------------------------------------------|----------------------------|
| Image frames | Brightness ×0.7 to ×1.3, contrast ×0.8 to ×1.2    | Different lighting         |
| Image frames | Shift of up to 10 pixels, the same across a clip  | Different camera placement |
| Image frames | Light random noise                                | Grainy webcams             |
| Landmarks    | Small coordinate jitter where a hand was detected | Tracking errors            |

Clips are not flipped, because the choice of left or right hand can carry meaning, and heavy rotation or cropping was avoided because it could hide the hands.

## Progress, discussions and challenges

**Progress this phase**

- Downloaded FSL-105 and wrote a loader that extracts clips.zip and links every clip to train.csv, test.csv and labels.csv.

- Audited the clips for unreadable files, exact and near duplicates, class balance and clip lengths.

- Built the training, validation and test partitions from the official split.

- Extracted 16 letterboxed frames and 32 frames of hand landmarks for every clip and saved them to disk.

**Discussions and Decisions**

- **Official split.** The published train and test lists were kept, with the validation set carved out of the training clips, so the test set stays untouched.

- **Frame handling.** Frames are letterboxed instead of squashed so hands keep their shape, and nothing is flipped horizontally because left and right hands can carry meaning.

- **Landmark features.** Landmarks are measured relative to the wrist and scaled by hand size, with the wrist's position added, so the features do not depend on where the signer stands or how large the hands appear.

- **Caching.** Frames and landmarks are computed once and saved, so training never decodes a video again.

**Challenges Encountered and Solutions**

Table 5. Challenges and how they were addressed

| **Challenge**                                                                      | **Solution**                                                                                                                                                                                             |
|------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Newer MediaPipe releases removed the interface the code first used.                | The loader detects the installed version and uses the newer hand-landmarker interface.                                                                                                                   |
| A KeyError for the missing det field came from incomplete or outdated cache files. | Every cache file is now checked for all required fields and rebuilt if incomplete. Because files are named by each clip's position in the table, the cache must be cleared whenever the dataset changes. |
| The CSV column names were not known in advance.                                    | The loader finds the class and clip number in each row, with settings to override the columns.                                                                                                           |
| MediaPipe found a hand in only about a third of the frames.                        | Missing hands are zero-filled and flagged; the effect on accuracy will be checked in later phases.                                                                                                       |

## References

Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). MediaPipe: A framework for building perception pipelines (arXiv:1906.08172). arXiv. [https://arxiv.org/abs/1906.08172](https://arxiv.org/abs/1906.08172)

Tupal, I. J. (2023). FSL-105: A dataset for recognizing 105 Filipino sign language videos (Version 2) \[Data set\]. Mendeley Data. [https://doi.org/10.17632/48y2y99mb9.2](https://doi.org/10.17632/48y2y99mb9.2)
