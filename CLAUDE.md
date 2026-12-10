# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Final project for an introductory machine learning course (French-language course; notebook text and comments mix French and English). The goal is to determine **which musical note is played and for how long** from an audio signal.

To do so, the GuitarSet (https://zenodo.org/records/3371780) is used to train the different models used.

The models need to predict all possible chords, from A# maj to G min and also silence.

Three different models are trained, an SVM, a random forest and a MLP.

The goal is to obtain an accuracy of at least 90% on all three, and then compare the number of parameters, latency, numbers of operations to obtain such accuracy.

The duration of a note is not important for training and will be determined by a later script, independant of training.

## Environment

- Python 3.12, in a local virtualenv at `.venv/` (git-ignored). The notebook kernel is `.venv (3.12.10)`.
- Audio/training data lives in `data/`, which is git-ignored — it is not in the repo and must be obtained separately.
- `data/` is composed of `annotations/`, the chords/notes played at each time, and `audio_mono-mic/`, the sound played.
- No build, lint, or test setup exists.

## Code structure

The script [commonDatabase.py] extracts features from the data by seperating in windows of time with overlap controlled by `overlapPercentage = 50`. A hann window is then applied on each windows before a fft is made. The fft is made with consideration that the discrete values must land into possible notes for a guitar. All the possible notes for a guitar form the entry data for the models with their labels (chords or silence) defined in `annotations/`. All frequency computations depend on the global `SAMPLING_FREQ = 44100` Hz defined near the top of the notebook.

The script [dataAnalyse.py] shows the t-sne of all possible chords or silence.

The training set is composed of players 1-5 in the dataset and the test set is composed of player 6. These must be changable.

The script [svmTraining.py] does the training for the SVM and shows the performance on a test set.
The script [forestTraining.py] does the training for the random forest and shows the performance on a test set.
The script [MLPTraining.py] does the training for the MLP and shows the performance on a test set.

The script [comparePerfomance.py] compares the results from the different models.