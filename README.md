# Dance Technique Classifier

Can a computer tell modern dance techniques apart from body movement alone? I used pose tracking on archival dance videos to compare five: Graham, Limón, Horton, Cunningham, and Taylor.

**Short answer:** partly. It was right 65% of the time when it had seen other parts of the same video, and 44% on videos it had never seen. Always guessing the most common technique would get 27%.

I trained as a dancer before engineering, and this was my final project for ESE 588 at Stony Brook University.

## How it works

1. MediaPipe finds 33 body points in each video frame.
2. The videos are split into windows of 720 tracked frames.
3. Each window becomes 147 numbers describing posture, joint angles, movement, and left-right differences.
4. K-nearest neighbors (KNN) and a support vector machine (SVM) try to name the technique.

## Results

The data has 408 windows from 57 video files.

| Test | KNN | SVM |
| --- | --- | --- |
| One window held out | 65% | 65% |
| Whole video held out, average per video | 34% | 47% |
| Whole video held out, all windows together | | 44% |

Holding out the whole video is the fairer test. Windows from the same video share a dancer, a camera, and choreography, so holding out one window makes the problem look easier than it is.

## What limits it

- **Frame rate:** the code assumes 24 frames per second, but 51 of the 60 tracked files were not close to that.
- **Missed poses:** 55 of the 60 files have gaps where no body was found.
- **Video edits:** 263 of the 414 possible windows contain a jump that may be a cut.
- **Uneven data:** three videos make up 169 of the 408 windows.

It is a feasibility study, not a tool for labeling dance.

## Run it

```bash
pip install -r requirements.txt
python3 classifier.py
```

This reproduces the results above from `features.csv`. The videos and tracked body points are not included. The scripts below, other than `synthetic_experiments.py`, need your own.

## Files

- `classifier.py`: trains and tests the models
- `features.csv`: the 147 features for each window
- `batch_landmarks.py`: tracks body points in videos
- `feature_engineering.py`: turns body points into features. It overwrites `features.csv`.
- `data_quality_audit.py`: checks frame rates, gaps, and cuts
- `synthetic_experiments.py`: tests both models on made-up data
- `pilot_full_frame_extraction.py`: a trial that keeps every frame, even when no body is found
