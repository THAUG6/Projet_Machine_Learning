# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Final project for an introductory machine learning course (French-language course; notebook text and comments mix French and English). The goal is to determine **which musical note is played and for how long** from an audio signal.

To do so, the GuitarSet (https://zenodo.org/records/3371780) is used to train the different models used.

The code lives in `chords/`, with three models (an SVM, a random forest and a MLP) that predict all possible chords, from A# maj to G min and also silence.

The goal is to obtain an accuracy of at least 90% with all three models, and then compare the number of parameters, latency, numbers of operations to obtain such accuracy.

The duration of a note is not important for training and will be determined by a later script, independant of training.

## Environment

- Python 3.12, in a local virtualenv at `.venv/` (git-ignored). The notebook kernel is `.venv (3.12.10)`.
- Audio/training data lives in `data/`, which is git-ignored — it is not in the repo and must be obtained separately.
- `data/` is composed of `annotations/`, the chords/notes played at each time, and `audio_mono-mic/`, the sound played.
- Dependencies: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- No build, lint, or test setup exists.

## Commands

Run from the repo root with the venv's Python (`.venv\Scripts\python.exe`). Scripts write to `chords/results/` and `chords/models/` (models are git-ignored).

```powershell
# Chords
python chords/commonDatabase.py       # build the feature cache (~25 s) and print class counts
python chords/dataAnalyse.py          # t-SNE -> chords/results/tsne.png, tsne_per_class.png
python chords/svmTraining.py          # each training script writes chords/results/<model>.json
python chords/forestTraining.py
python chords/MLPTraining.py
python chords/comparePerfomance.py    # table + comparison.png, confusion_matrices.png
python chords/majorMinorAnalyse.py    # why minors are predicted major (needs the chord MLP) -> major_minor_fft.png
```

Options for every training script: `--train-players 00 01 02 03 04 --test-players 05` (file prefixes 00-05 = players 1-6). The scripts use comp recordings only (`--include-solo` adds the solos). Each script also has its own hyperparameter flags (`--help`). Run all three models with the same split before comparing; `comparePerfomance.py` warns if they differ.

## Code structure

### Chords (`chords/`)

The script [chords/commonDatabase.py] extracts features from the data by seperating in windows of time with overlap controlled by `overlapPercentage = 50`. A hann window is then applied on each windows before a fft is made. The fft is made with consideration that the discrete values must land into possible notes for a guitar. All the possible notes for a guitar form the entry data for the models with their labels (chords or silence) defined in `annotations/`. All frequency computations depend on the global `SAMPLING_FREQ = 44100` Hz defined near the top of the script.

Implementation details of `commonDatabase.py`:
- Windows of `WINDOW_SIZE = 8192` samples, FFT zero-padded to `N_FFT = 16384`. The power spectrum is summed into semitone bands centred on each guitar note (MIDI 40-86, E2-D6, 47 features), then `log10`.
- Labels come from the first `chord` annotation of each `.jams` file (the lead sheet). `QUALITY_MAP` folds `7` chords into `maj` and drops `hdim7` windows. A window is labelled silence (`N`) when no `note_midi` note is sounding at its centre. Class order is `CLASS_NAMES` (24 chords sorted, then `N`).
- Features are cached in `data/features_*.npz`, with the parameters in the file name. Delete the cache after changing the labelling code.
- `report()` and `measure_latency()` are shared by the training scripts so the metrics (accuracy, parameters, ops per window, single-thread latency) are computed the same way for all models.

The script [chords/dataAnalyse.py] shows the t-sne of all possible chords or silence.

The training set is composed of players 1-5 in the dataset and the test set is composed of player 6. These must be changable.

The script [chords/svmTraining.py] does the training for the SVM and shows the performance on a test set.
The script [chords/forestTraining.py] does the training for the random forest and shows the performance on a test set.
The script [chords/MLPTraining.py] does the training for the MLP and shows the performance on a test set.

The script [chords/comparePerfomance.py] compares the results from the different models.

## Current results and known limits

Chords: with the defaults (players 00-04 train, 05 test, comp only), test accuracy is about 70-73% for all three models. The 90% target is not reached. The main reason is the labels: in only ~56% of sounding windows is the chord's third (which tells major from minor) actually played, and ~12% of chord segments never contain it (power chords, bass lines). `majorMinorAnalyse.py` shows it on the MLP's errors: of the minor windows predicted as the same-root major, 59% contain no third, 28% contain only the major third (the lead sheet says minor but the performed annotation is e.g. `F:7`), and only 13% contain the minor third.

