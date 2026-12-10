# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Final project for an introductory machine learning course (French-language course; notebook text and comments mix French and English). The goal is to determine **which musical note is played and for how long** from an audio signal.

To do so, the GuitarSet (https://zenodo.org/records/3371780) is used to train the different models used.

Two approaches live in separate folders, each with three models (an SVM, a random forest and a MLP):
- `chords/`: the models predict all possible chords, from A# maj to G min and also silence.
- `notes/`: the models predict which notes are sounding (inputs are the guitar notes, outputs are the guitar notes too).
- `isolated_chords/`: the `chords/` pipeline applied to another dataset, [isolated guitar chords](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords) (one strummed chord per ~5.5 s clip, same 24 chords + Noise).

The goal is to obtain an accuracy of at least 90% on all three, and then compare the number of parameters, latency, numbers of operations to obtain such accuracy.

The duration of a note is not important for training and will be determined by a later script, independant of training.

## Environment

- Python 3.12, in a local virtualenv at `.venv/` (git-ignored). The notebook kernel is `.venv (3.12.10)`.
- Audio/training data lives in `data/`, which is git-ignored — it is not in the repo and must be obtained separately.
- `data/` is composed of `annotations/`, the chords/notes played at each time, and `audio_mono-mic/`, the sound played.
- Dependencies: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- No build, lint, or test setup exists.

## Commands

Run from the repo root with the venv's Python (`.venv\Scripts\python.exe`). Each folder writes to its own `results/` and `models/` (models are git-ignored).

```powershell
# Chords
python chords/commonDatabase.py       # build the feature cache (~25 s) and print class counts
python chords/dataAnalyse.py          # t-SNE -> chords/results/tsne.png, tsne_per_class.png
python chords/svmTraining.py          # each training script writes chords/results/<model>.json
python chords/forestTraining.py
python chords/MLPTraining.py
python chords/comparePerfomance.py    # table + comparison.png, confusion_matrices.png
python chords/majorMinorAnalyse.py    # why minors are predicted major (needs the chord MLP) -> major_minor_fft.png

# Notes
python notes/notesDatabase.py         # build the note-label cache (~25 s) and print note counts
python notes/svmTraining.py           # each training script writes notes/results/<model>.json
python notes/forestTraining.py
python notes/MLPTraining.py
python notes/comparePerfomance.py     # table + notes/results/comparison.png
python notes/pianoRoll.py             # annotated vs predicted notes over time -> piano_roll.png (--file, --start, --duration)

# Isolated chords (downloads the dataset, ~430 MB, into the Hugging Face cache on first run)
python isolated_chords/isolatedDatabase.py   # build the feature cache and print class counts
python isolated_chords/svmTraining.py        # each writes isolated_chords/results/<model>.json
python isolated_chords/forestTraining.py
python isolated_chords/MLPTraining.py
python isolated_chords/comparePerfomance.py  # table + comparison.png, confusion_matrices.png
python isolated_chords/dataAnalyse.py        # t-SNE -> tsne.png, tsne_per_class.png
python isolated_chords/crossDataset.py       # GuitarSet models on this dataset and vice versa (needs both folders' models)
```

Shared options for every training script: `--train-players 00 01 02 03 04 --test-players 05` (file prefixes 00-05 = players 1-6). Chord scripts use comp recordings only (`--include-solo` adds the solos); note scripts use comp and solo (`--comp-only` restricts). Each script also has its own hyperparameter flags (`--help`). Run all three models of a folder with the same split before comparing; `comparePerfomance.py` warns if they differ.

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

### Notes (`notes/`)

- [notes/notesDatabase.py] reuses the chord feature extraction (it appends `chords/` to `sys.path` and imports `commonDatabase`), so the 47 inputs are identical. The outputs are 47 binary labels on the same notes (MIDI 40-86): 1 if a `note_midi` annotation covers the window centre. It is multi-label (several notes at once). Cache: `data/notes_*.npz`.
- Metrics are frame-level over every (window, note) pair: precision, recall, F1 (main metric), frame accuracy TP / (TP + FP + FN) (correct silences are excluded, otherwise predicting nothing scores ~95 %), and exact match (all 47 outputs right).
- SVM: one binary RBF SVM per note (`OneVsRestClassifier`, parallel), trained on 20,000 random windows by default (`--max-train-samples`). Random forest: native multi-output, `min_samples_leaf 10` and 50 trees because each leaf stores 47 × 2 values (fully grown trees would take GBs). MLP: 47 sigmoid outputs, binary cross-entropy, `--threshold 0.5`.
- Annotated notes only reach MIDI 81 (A5); A#5-D6 never sound, so those outputs are always 0.

### Isolated chords (`isolated_chords/`)

- [isolated_chords/isolatedDatabase.py] gets the files with `huggingface_hub.snapshot_download` and reads the WAVs directly (`datasets.load_dataset` would need `torchcodec` to decode audio). It converts the few stereo / 16 kHz / 48 kHz / 24-bit files to mono 44.1 kHz.
- Same features as `chords/` (it imports `chords/commonDatabase.py`) and the same 25 classes (`A` -> `A:maj`, `Am` -> `A:min`, `Noise` -> `N`). Every window of a clip gets the clip's label; chord-clip windows more than `SILENCE_DB = 30` dB below the clip's loudest window are dropped. Uses the dataset's own Train/Test split (no players). Cache: `data/isolated_*.npz`.
- The training scripts reuse the `chords/` models and counts through `chords_module()` (importlib), because this folder has scripts with the same names.
- Two metrics: window accuracy, and clip accuracy (majority vote of a clip's windows).

## Current results and known limits

Chords: with the defaults (players 00-04 train, 05 test, comp only), test accuracy is about 70-73% for all three models. The 90% target is not reached. The main reason is the labels: in only ~56% of sounding windows is the chord's third (which tells major from minor) actually played, and ~12% of chord segments never contain it (power chords, bass lines). `majorMinorAnalyse.py` shows it on the MLP's errors: of the minor windows predicted as the same-root major, 59% contain no third, 28% contain only the major third (the lead sheet says minor but the performed annotation is e.g. `F:7`), and only 13% contain the minor third.

Notes (players 00-04 train, 05 test, comp and solo): F1 82.8% (MLP), 81.5% (SVM), 66.5% (random forest, high precision 89% but recall 53%). The piano roll shows many "extra" predictions just after annotated notes end, where the string probably still rings.

Isolated chords (dataset Train -> Test): clip accuracy 91.2% (SVM), 95.2% (random forest), 95.9% (MLP), so the 90% target is reached per clip; window accuracy 76-87%. The Noise class is the weakest (only 3 training recordings). Cross-dataset: GuitarSet models reach 81-87% clip accuracy on this dataset, but models trained on it reach only 34-45% on GuitarSet (one guitar, isolated strums).
