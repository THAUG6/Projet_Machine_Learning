"""
Reconnaissance d'accords : accords synthétiques IDMT-SMT-Guitar + test croisé GuitarSet.

À lancer depuis le dossier du projet (là où se trouvent data/ et bonData/) :
    python temporel_chords_model_v2.py
Les figures s'affichent l'une après l'autre : fermer la fenêtre pour passer à la suite.
"""
#!/usr/bin/env python

# ## Détermination de la note et de la durée d'une note jouée
# 


import numpy as np
import matplotlib.pyplot as plt
# import pytorch
import librosa


SAMPLING_FREQ = 44100 # Hz


def DataLoader(path : str):
    # Load the audio file
    audio_data, sampling_rate = librosa.load(path, sr=SAMPLING_FREQ)
    return audio_data, sampling_rate


# Fenêtres glissantes (qui se chevauchent) : longueur WindowSize, pas Hop (en échantillons)
# Renvoie une VUE (sans copie mémoire) : indispensable maintenant que les enregistrements d'accords sont longs.
def SeperateInWindows(Data, WindowSize, Hop=None):
    Hop = Hop or WindowSize  # Hop == WindowSize -> pas de chevauchement
    return np.lib.stride_tricks.sliding_window_view(Data, WindowSize)[::Hop]


def FrequencyOfWindows(Windows, PadFactor=2):
    # Fenêtre de Hann (réduit les fuites spectrales) + zero-padding (PadFactor x) pour interpoler le spectre
    if len(Windows) == 0:
        return np.array([]), np.empty((0, 0))

    n = Windows.shape[1]
    hann = np.hanning(n)
    n_fft = n * PadFactor
    freq_bins = np.fft.rfftfreq(n_fft, d=1 / SAMPLING_FREQ)
    spectra = np.abs(np.fft.rfft(Windows * hann, n=n_fft, axis=1))
    return freq_bins, spectra


# --- Descripteurs : énergie dans une bande de +/- CENTS autour de chaque note -------------------
# Avant : on lisait UN SEUL bin FFT (le plus proche de la fréquence théorique de la note). Sur une
# guitare réelle (désaccordée de quelques cents, cordes qui "tirent" avec l'attaque) ce bin peut
# tomber à côté du pic. On prend maintenant le maximum du spectre dans la bande [-50, +50] cents.
def NoteRanges(NoteFrequencies, FreqBins, cents=50):
    r = 2 ** (cents / 1200)
    ranges = []
    for f in np.asarray(NoteFrequencies, dtype=float):
        lo = int(np.searchsorted(FreqBins, f / r, side="left"))
        hi = int(np.searchsorted(FreqBins, f * r, side="left"))
        if hi <= lo:
            raise ValueError(f"bande vide pour {f:.1f} Hz : fenêtre trop courte ou PadFactor trop faible")
        ranges.append((lo, hi))
    return ranges

def ApplyRanges(Spectrum, ranges, reduce="max"):
    fn = np.max if reduce == "max" else np.sum
    return np.stack([fn(Spectrum[:, lo:hi], axis=1) for lo, hi in ranges], axis=1)

def SeperateSpectrumWithNotes(Spectrum, NoteFrequencies, FreqBins, cents=50, reduce="max"):
    # Spectrum: (n_windows, n_bins) magnitudes from rfft, FreqBins: matching frequency axis (rfftfreq)
    # Returns one {note_freq: valeur de bande} dict per window (même format qu'avant)
    X = ApplyRanges(Spectrum, NoteRanges(NoteFrequencies, FreqBins, cents), reduce)
    return [{float(f): v for f, v in zip(NoteFrequencies, row)} for row in X]

def WindowFeatures(Windows, NoteFrequencies, PadFactor=2, cents=50, reduce="max", chunk=256, indices=None):
    """Fenêtres -> matrice (n_fenêtres x n_notes), calculée par paquets pour ne pas saturer la mémoire.
    `indices` permet de ne traiter qu'un sous-ensemble de fenêtres (ex. celles qui ont une étiquette)."""
    n = Windows.shape[1]
    hann = np.hanning(n)
    n_fft = n * PadFactor
    freq_bins = np.fft.rfftfreq(n_fft, d=1 / SAMPLING_FREQ)
    ranges = NoteRanges(NoteFrequencies, freq_bins, cents)
    idx = np.arange(len(Windows)) if indices is None else np.asarray(indices)
    out = np.empty((len(idx), len(NoteFrequencies)), dtype=np.float32)
    for a in range(0, len(idx), chunk):
        w = Windows[idx[a:a + chunk]] * hann
        spec = np.abs(np.fft.rfft(w, n=n_fft, axis=1))
        out[a:a + chunk] = ApplyRanges(spec, ranges, reduce)
    return out


# ## Étiquetage des fenêtres avec les notes (annotations XML)


import xml.etree.ElementTree as ET
from pathlib import Path

# Toutes les notes d'une guitare (MIDI 40 = E2 ... 84 = C6), avec leur nom
MIDI_NOTES = np.arange(40, 85)
NOTE_NAMES = [librosa.midi_to_note(m) for m in MIDI_NOTES]
NOTE_FREQS = librosa.midi_to_hz(MIDI_NOTES)

SILENCE = -1  # étiquette des fenêtres où aucune note n'est jouée

def LoadAnnotations(xml_path):
    """Lit le fichier XML (IDMT-SMT-GUITAR) -> liste d'événements (onset, offset, pitch MIDI, frette, corde)."""
    root = ET.parse(xml_path).getroot()
    return [
        {
            "onset": float(ev.findtext("onsetSec")),
            "offset": float(ev.findtext("offsetSec")),
            "pitch": int(ev.findtext("pitch")),
            "fret": int(ev.findtext("fretNumber")),
            "string": int(ev.findtext("stringNumber")),
        }
        for ev in root.iter("event")
    ]

def LabelWindows(n_windows, window_size, hop, events, sr=SAMPLING_FREQ, min_overlap=0.5, key="pitch"):
    """Étiquette chaque fenêtre [i*hop, i*hop + window_size] avec la note (pitch MIDI) jouée.
    Une fenêtre reçoit l'étiquette (ev[key] : "pitch" pour une note, "chord" pour un accord) de l'événement qui la recouvre le plus, à condition que
    le recouvrement soit >= min_overlap * durée de la fenêtre. Sinon -> SILENCE."""
    win_dur = window_size / sr
    labels = np.full(n_windows, SILENCE, dtype=int)
    for i in range(n_windows):
        t0 = i * hop / sr
        t1 = t0 + win_dur
        best_overlap, best_pitch = 0.0, SILENCE
        for ev in events:
            overlap = min(t1, ev["offset"]) - max(t0, ev["onset"])
            if overlap > best_overlap:
                best_overlap, best_pitch = overlap, ev[key]
        if best_overlap >= min_overlap * win_dur:
            labels[i] = best_pitch
    return labels

def MidiToName(m):
    return "silence" if m == SILENCE else librosa.midi_to_note(m)


WINDOW_SEC = 0.4   # longueur d'une fenêtre -> résolution ~ 1/0.4 = 2.5 Hz (avant zero-padding)
HOP_SEC = 0.05     # pas entre deux fenêtres -> 20 fenêtres par seconde
CENTS = 50         # demi-largeur (en cents) de la bande analysée autour de chaque note

def BuildLabelledDataset(audio_path, xml_path, window_sec=WINDOW_SEC, hop_sec=HOP_SEC, note_freqs=NOTE_FREQS):
    """Retourne X (n_fenêtres x n_notes : énergie par bande autour de chaque note),
    y (pitch MIDI, -1 = silence) et t (temps de début de chaque fenêtre en s)."""
    audio, _ = DataLoader(audio_path)
    window_size = int(window_sec * SAMPLING_FREQ)
    hop = int(hop_sec * SAMPLING_FREQ)
    windows = SeperateInWindows(audio, window_size, hop)
    X = WindowFeatures(windows, note_freqs, cents=CENTS)
    y = LabelWindows(len(windows), window_size, hop, LoadAnnotations(xml_path))
    t = np.arange(len(windows)) * hop / SAMPLING_FREQ
    return X, y, t

def BuildDatasetFromFolder(audio_dir, annotation_dir, window_sec=WINDOW_SEC, hop_sec=HOP_SEC):
    """Plusieurs fichiers (une corde par fichier, etc.) : le XML a le même nom que le .wav."""
    Xs, ys, files = [], [], []
    for wav in sorted(Path(audio_dir).glob("*.wav")):
        xml = Path(annotation_dir) / (wav.stem + ".xml")
        if not xml.exists():
            print("pas d'annotation pour", wav.name)
            continue
        X, y, _ = BuildLabelledDataset(str(wav), str(xml), window_sec, hop_sec)
        Xs.append(X); ys.append(y); files += [wav.name] * len(y)
    return np.vstack(Xs), np.concatenate(ys), np.array(files)


AUDIO_PATH = "data/IDMT-SMT-GUITAR_V2/dataset2/audio/AR_A_fret_0-20.wav"
XML_PATH = "data/IDMT-SMT-GUITAR_V2/dataset2/annotation/AR_A_fret_0-20.xml"

WindowSize = int(WINDOW_SEC * SAMPLING_FREQ)  # samples par fenêtre
Hop = int(HOP_SEC * SAMPLING_FREQ)            # samples entre deux fenêtres
data = DataLoader(AUDIO_PATH)
Windows = SeperateInWindows(data[0], WindowSize, Hop)
freq_bins, spectra = FrequencyOfWindows(Windows)

plt.figure(figsize=(12, 6))
plt.plot(freq_bins, spectra[0, :])
plt.xlim(0, 2000)
plt.show()

# Densité spectrale aux fréquences de chaque note + étiquette (note jouée) de chaque fenêtre
noteFrequencies = NOTE_FREQS
noteSpectrum = SeperateSpectrumWithNotes(spectra, noteFrequencies, freq_bins)
labels = LabelWindows(len(Windows), WindowSize, Hop, LoadAnnotations(XML_PATH))

print(len(Windows))
windowsNum = int(10.0 / HOP_SEC)  # fenêtre commençant à t = 10 s

print("note annotée      :", MidiToName(labels[windowsNum]))
print("pic dans le spectre:", NOTE_NAMES[np.argmax(list(noteSpectrum[windowsNum].values()))])
plt.figure(figsize=(12, 6))
plt.plot(NOTE_NAMES, list(noteSpectrum[windowsNum].values()))
plt.xticks(rotation=90)
plt.title(f"Fenêtre {windowsNum} - note annotée : {MidiToName(labels[windowsNum])}")
plt.show()

# Jeu de données étiqueté : X = densité spectrale par note, y = note (MIDI), -1 = silence
X, y, t = BuildLabelledDataset(AUDIO_PATH, XML_PATH)
print(X.shape, y.shape)
for m in np.unique(y):
    print(f"{MidiToName(m):>8} : {np.sum(y == m)} fenêtres")

# Vérification visuelle : spectrogramme des notes + étiquettes dans le temps
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
ax1.imshow(X.T, aspect="auto", origin="lower", extent=[t[0], t[-1], 0, len(NOTE_NAMES)])
ax1.set_yticks(np.arange(len(NOTE_NAMES))[::4] + 0.5)
ax1.set_yticklabels(NOTE_NAMES[::4])
ax1.set_ylabel("note")
ax2.step(t, np.where(y == SILENCE, np.nan, y), where="post")
ax2.set_ylabel("étiquette (MIDI)")
ax2.set_xlabel("temps (s)")
plt.show()

# Pour plusieurs fichiers :
# X, y, files = BuildDatasetFromFolder("data/IDMT-SMT-GUITAR_V2/dataset2/audio",
#                                      "data/IDMT-SMT-GUITAR_V2/dataset2/annotation")


# ## Accords synthétiques : 24 accords majeurs / mineurs
# On additionne des enregistrements de notes isolées pour former chaque accord, puis on étiquette les fenêtres avec le nom de l'accord (même convention que GuitarSet : `C:maj`, `A#:min`...). Les accords sont joués avec **plusieurs formes** (ouverts, barrés en forme de E / A / D, variantes 7e), avec ou sans la quinte, et passent par une **réverbération / un filtre aléatoires**.


STANDARD_TUNING = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4 (MIDI)

# Même convention de noms que GuitarSet (dièses uniquement) -> 24 classes : 12 fondamentales x {maj, min}
ROOT_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CHORD_NAMES = [f"{r}:{m}" for r in ROOT_NAMES for m in ("maj", "min")]   # indice = étiquette de classe (SILENCE = -1)

# Formes mobiles : (nom, mode, frettes de la corde grave (E) à l'aiguë (e), x = corde non jouée, corde de la fondamentale)
# Le barré (décalage en frettes) est calculé pour que la fondamentale tombe sur la bonne note.
MOVABLE_SHAPES = [
    ("E",   "maj", "022100", 0), ("E",   "min", "022000", 0),
    ("A",   "maj", "x02220", 1), ("A",   "min", "x02210", 1),
    ("D",   "maj", "xx0232", 2), ("D",   "min", "xx0231", 2),
    # variantes 7e : même tierce, donc même étiquette (dominante 7 -> maj, mineur 7 -> min, comme GuitarSet)
    ("E7",  "maj", "020100", 0), ("Em7", "min", "020000", 0),
    ("A7",  "maj", "x02020", 1), ("Am7", "min", "x02010", 1),
    ("D7",  "maj", "xx0212", 2), ("Dm7", "min", "xx0211", 2),
]
# Accords ouverts qui ne sont pas des formes mobiles
FIXED_SHAPES = [("C:maj", "x32010"), ("G:maj", "320003")]

def ChordVoicings(label):
    """Toutes les façons (listes de notes MIDI) de jouer l'accord `label` avec les formes ci-dessus."""
    root, mode = label.split(":")
    pc = ROOT_NAMES.index(root)
    out = []
    for _, m, frets, root_string in MOVABLE_SHAPES:
        if m != mode:
            continue
        offset = (pc - STANDARD_TUNING[root_string]) % 12      # position du barré
        out.append([s + int(f) + offset for s, f in zip(STANDARD_TUNING, frets) if f != "x"])
    for lab, frets in FIXED_SHAPES:
        if lab == label:
            out.append([s + int(f) for s, f in zip(STANDARD_TUNING, frets) if f != "x"])
    return out

# Vérification : la note la plus grave est la fondamentale et la tierce correspond au mode
for label in CHORD_NAMES:
    root, mode = label.split(":")
    r = ROOT_NAMES.index(root)
    third = (r + (4 if mode == "maj" else 3)) % 12
    for v in ChordVoicings(label):
        assert min(v) % 12 == r and third in {m % 12 for m in v}, (label, v)

print(len(CHORD_NAMES), "accords ;", sum(len(ChordVoicings(c)) for c in CHORD_NAMES), "voicings au total")
for label in ["C:maj", "A#:min", "F#:maj"]:
    for v in ChordVoicings(label):
        print(f"{label:>7} ->", " ".join(librosa.midi_to_note(m) for m in v))


# Banque de notes : tous les segments de notes isolées, classés par pitch MIDI
def ExtractNoteSegments(audio, events, sr=SAMPLING_FREQ, pre=0.01):
    bank = {}
    fade = int(0.005 * sr)
    for ev in events:
        a = max(int((ev["onset"] - pre) * sr), 0)
        b = int(ev["offset"] * sr)
        seg = audio[a:b].copy()
        if len(seg) <= 2 * fade:
            continue
        seg /= np.sqrt(np.mean(seg ** 2)) + 1e-9      # même niveau RMS pour toutes les notes
        seg[:fade] *= np.linspace(0, 1, fade)           # fondu pour éviter les clics
        seg[-fade:] *= np.linspace(1, 0, fade)
        bank.setdefault(ev["pitch"], []).append(seg)
    return bank

def BuildNoteBank(pairs):
    """pairs = [(chemin_wav, chemin_xml), ...] -> {pitch MIDI: [segments audio]}"""
    bank = {}
    for wav, xml in pairs:
        audio, _ = DataLoader(str(wav))
        for m, segs in ExtractNoteSegments(audio, LoadAnnotations(xml)).items():
            bank.setdefault(m, []).extend(segs)
    return bank

# Fichiers de notes isolées uniquement (une corde, toutes les frettes), ex. AR_A_fret_0-20.wav.
# Si le dossier contient aussi des enregistrements d'accords ou de phrases, ils ne doivent PAS
# entrer dans la banque : leurs segments contiendraient plusieurs notes. À adapter si besoin.
BANK_PATTERN = "*_fret_*.wav"

def ListNotePairs(audio_dir, annotation_dir, pattern=BANK_PATTERN):
    pairs = []
    for w in sorted(Path(audio_dir).glob(pattern)):
        x = Path(annotation_dir) / (w.stem + ".xml")
        if x.exists():
            pairs.append((w, x))
    return pairs

def GuitarOf(path):
    """Identifiant de la guitare = préfixe du nom de fichier (ex. 'AR' dans AR_A_fret_0-20.wav). À vérifier/adapter."""
    return Path(path).stem.split("_")[0]

def SplitBankByGuitar(pairs, test_guitars):
    """Banque d'entraînement et banque de test construites avec des GUITARES différentes :
    aucune note du test n'a été entendue à l'entraînement."""
    train = [p for p in pairs if GuitarOf(p[0]) not in test_guitars]
    test = [p for p in pairs if GuitarOf(p[0]) in test_guitars]
    return BuildNoteBank(train), BuildNoteBank(test)

def SplitBankByInstance(bank, test_fraction=0.3, seed=0):
    """Repli s'il n'y a qu'une seule guitare : on sépare les EXEMPLAIRES de chaque hauteur.
    Moins strict (même guitare, même micro) mais jamais le même enregistrement des deux côtés."""
    rng = np.random.default_rng(seed)
    train, test = {}, {}
    for m, segs in bank.items():
        idx = rng.permutation(len(segs))
        n_te = 0 if len(segs) < 2 else max(1, min(int(round(test_fraction * len(segs))), len(segs) - 1))
        if len(idx[n_te:]):
            train[m] = [segs[i] for i in idx[n_te:]]
        if n_te:
            test[m] = [segs[i] for i in idx[:n_te]]
    return train, test

def BankSummary(bank, name):
    pitches = sorted(bank)
    missing = [m for m in MIDI_NOTES if m not in bank]
    print(f"{name:>16} : {sum(len(v) for v in bank.values()):4d} notes, {len(pitches):2d} hauteurs "
          f"({MidiToName(pitches[0])} à {MidiToName(pitches[-1])}), {len(missing)} hauteurs manquantes sur E2-C6")

def ResolveChord(notes, bank):
    """Notes MIDI d'un accord -> notes disponibles dans la banque.
    Une note absente est remplacée par la même note à l'octave la plus proche disponible
    (doublons supprimés). Retourne (notes utilisables, [(note voulue, note utilisée), ...])."""
    resolved, folded = [], []
    for m in notes:
        r = m
        if r not in bank:
            cands = [m + 12 * k for k in range(-4, 5) if (m + 12 * k) in bank]
            if not cands:
                continue
            r = min(cands, key=lambda c: abs(c - m))
            folded.append((m, r))
        if r not in resolved:
            resolved.append(r)
    return resolved, folded


from scipy.signal import fftconvolve, lfilter, butter

def AugmentRoom(x, rng, sr=SAMPLING_FREQ, p_reverb=0.7, p_filter=0.5):
    """Réverbération aléatoire (réponse impulsionnelle bruitée à décroissance exponentielle)
    + filtre passe-bas aléatoire (guitare/ampli plus ou moins brillant). Même longueur en sortie."""
    out = x
    if rng.random() < p_reverb:
        rt = rng.uniform(0.05, 0.4)                       # durée de décroissance (s)
        n = int(rt * sr)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        ir[0] = 1.0                                       # son direct
        wet = fftconvolve(x, ir)[:len(x)]
        wet *= np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(wet ** 2)) + 1e-9)
        w = rng.uniform(0.1, 0.5)
        out = (1 - w) * x + w * wet
    if rng.random() < p_filter:
        b, a = butter(1, rng.uniform(2000, 8000) / (sr / 2), btype="low")
        out = lfilter(b, a, out)
    return out * (0.9 / (np.max(np.abs(out)) + 1e-9))

def DropNonEssential(notes, label, rng, p=0.3):
    """Avec probabilité p, retire une note qui n'est NI la fondamentale NI la tierce
    (jamais la tierce : sans elle, majeur et mineur ne seraient plus distinguables, donc plus étiquetables)."""
    root, mode = label.split(":")
    r = ROOT_NAMES.index(root)
    third = (r + (4 if mode == "maj" else 3)) % 12
    if rng.random() < p and len(notes) > 3:
        cand = [m for m in notes if m % 12 not in (r, third)]
        if cand:
            drop = cand[rng.integers(len(cand))]
            notes = [m for m in notes if m != drop]
    return notes

def MixChord(notes, bank, rng, strum_sec=(0.0, 0.04), gain_range=(0.6, 1.0), sr=SAMPLING_FREQ):
    """Additionne un segment de chaque note (gains aléatoires) avec un léger décalage de strum."""
    notes = sorted(notes)
    if rng.random() < 0.5:                       # strum vers le haut ou vers le bas
        notes = notes[::-1]
    strum = rng.uniform(*strum_sec)
    delays = (np.linspace(0, strum, len(notes)) * sr).astype(int) if len(notes) > 1 else [0]
    parts = []
    for m, d in zip(notes, delays):
        segs = bank[m]
        parts.append((d, segs[rng.integers(len(segs))] * rng.uniform(*gain_range)))
    mix = np.zeros(max(d + len(s) for d, s in parts))
    for d, s in parts:
        mix[d:d + len(s)] += s
    return mix * (0.9 / np.max(np.abs(mix)))

def BuildChordRecording(bank, rng, repeats=4, lead=0.5, gap=(0.3, 0.6), noise=0.002, sr=SAMPLING_FREQ, augment=True):
    """Enchaîne tous les accords (repeats fois chacun, ordre aléatoire) séparés par des silences.
    Chaque accord : voicing tiré au hasard, quinte parfois omise, réverbération / filtre aléatoires.
    Retourne l'audio et les événements [{onset, offset, chord}]."""
    seq = [i for _ in range(repeats) for i in range(len(CHORD_NAMES))]
    rng.shuffle(seq)
    pieces, events, t = [np.zeros(int(lead * sr))], [], lead
    for c in seq:
        label = CHORD_NAMES[c]
        voicings = ChordVoicings(label)
        voicing = DropNonEssential(voicings[rng.integers(len(voicings))], label, rng)
        notes, _ = ResolveChord(voicing, bank)
        if len(notes) < 2:
            continue
        mix = MixChord(notes, bank, rng)
        if augment:
            mix = AugmentRoom(mix, rng)
        events.append({"onset": t, "offset": t + len(mix) / sr, "chord": c})
        silence = np.zeros(int(rng.uniform(*gap) * sr))
        pieces += [mix, silence]
        t += (len(mix) + len(silence)) / sr
    audio = np.concatenate(pieces)
    return audio + noise * rng.standard_normal(len(audio)), events

def BuildChordDataset(bank, repeats=4, seed=0, window_sec=WINDOW_SEC, hop_sec=HOP_SEC, note_freqs=NOTE_FREQS, noise=0.002, augment=True):
    """Retourne X (énergie par bande), y (indice d'accord, -1 = silence), t, audio, events."""
    rng = np.random.default_rng(seed)
    audio, events = BuildChordRecording(bank, rng, repeats, noise=noise, augment=augment)
    window_size = int(window_sec * SAMPLING_FREQ)
    hop = int(hop_sec * SAMPLING_FREQ)
    windows = SeperateInWindows(audio, window_size, hop)
    X = WindowFeatures(windows, note_freqs, cents=CENTS)
    y = LabelWindows(len(windows), window_size, hop, events, key="chord")
    t = np.arange(len(windows)) * hop / SAMPLING_FREQ
    return X, y, t, audio, events


AUDIO_DIR = "data/IDMT-SMT-GUITAR_V2/dataset2/audio"
ANNOT_DIR = "data/IDMT-SMT-GUITAR_V2/dataset2/annotation"

# Toutes les cordes et toutes les guitares du dossier (et non plus un seul fichier) :
# un seul fichier "une corde" ne couvre que ~21 hauteurs, donc les graves (E2...) étaient ramenés à une autre octave.
PAIRS = ListNotePairs(AUDIO_DIR, ANNOT_DIR)
if not PAIRS:
    raise FileNotFoundError(f"aucun fichier {BANK_PATTERN} avec annotation dans {AUDIO_DIR}")
GUITARS = sorted({GuitarOf(w) for w, _ in PAIRS})
print(f"{len(PAIRS)} fichiers de notes ; guitares détectées (préfixe du nom) : {GUITARS}")

# Banque d'entraînement et banque de test issues de GUITARES DIFFÉRENTES
TEST_GUITARS = GUITARS[-1:] if len(GUITARS) >= 2 else None      # à adapter : par ex. ["LP"]
if TEST_GUITARS:
    BANK_TRAIN, BANK_TEST = SplitBankByGuitar(PAIRS, TEST_GUITARS)
    print("banque de test = guitare(s)", TEST_GUITARS)
else:
    print("ATTENTION : une seule guitare -> séparation par exemplaires de notes (évaluation moins stricte).")
    BANK_TRAIN, BANK_TEST = SplitBankByInstance(BuildNoteBank(PAIRS))
BankSummary(BANK_TRAIN, "banque train")
BankSummary(BANK_TEST, "banque test")
assert not set(map(id, [s for v in BANK_TRAIN.values() for s in v])) & set(map(id, [s for v in BANK_TEST.values() for s in v]))

for label in ["C:maj", "A#:min"]:
    used, folded = ResolveChord(ChordVoicings(label)[-1], BANK_TRAIN)
    print(f"{label:>7} : {len(used)} notes" + (f" ({len(folded)} ramenées à une autre octave)" if folded else ""))

Xc, yc, tc, audio_c, events_c = BuildChordDataset(BANK_TRAIN, repeats=1)
print(Xc.shape, yc.shape, f"| fenêtres de silence : {np.sum(yc == SILENCE)}")
# import soundfile as sf; sf.write("accords.wav", audio_c, SAMPLING_FREQ)  # pour écouter le résultat

# Vérification visuelle : spectrogramme des notes + accord étiqueté dans le temps (30 premières secondes)
sel = tc < 30
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
ax1.imshow(Xc[sel].T, aspect="auto", origin="lower", extent=[tc[sel][0], tc[sel][-1], 0, len(NOTE_NAMES)])
ax1.set_yticks(np.arange(len(NOTE_NAMES))[::4] + 0.5)
ax1.set_yticklabels(NOTE_NAMES[::4])
ax1.set_ylabel("note")
ax2.step(tc[sel], np.where(yc[sel] == SILENCE, np.nan, yc[sel]), where="post")
ax2.set_yticks(range(0, len(CHORD_NAMES), 2))
ax2.set_yticklabels(CHORD_NAMES[::2])
ax2.set_ylabel("accord étiqueté")
ax2.set_xlabel("temps (s)")
plt.show()


# Contrôle de cohérence des étiquettes : classification naïve par "chroma" (12 classes de hauteur)
# + comparaison avec un gabarit de triade par accord. Ce n'est pas un modèle final, juste un test.
# Avant (9 accords ouverts, 1 voicing, aucune dégradation) ce test donnait 1.00 : la tâche n'avait aucune ambiguïté.
# Ici les 7e, la quinte omise et la réverbération le rendent plus réaliste : < 1.00 est NORMAL.
def Chroma(X):
    C = np.zeros((len(X), 12))
    for j, m in enumerate(MIDI_NOTES):
        C[:, m % 12] += X[:, j]
    return C

templates = np.zeros((len(CHORD_NAMES), 12))
for c, name in enumerate(CHORD_NAMES):
    root, mode = name.split(":")
    r = ROOT_NAMES.index(root)
    for k in (0, 4 if mode == "maj" else 3, 7):
        templates[c, (r + k) % 12] = 1

C = Chroma(Xc)
C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
T = templates / np.linalg.norm(templates, axis=1, keepdims=True)
pred = (C @ T.T).argmax(axis=1)

m = yc != SILENCE
print(f"précision gabarit/chroma sur les fenêtres d'accord : {np.mean(pred[m] == yc[m]):.2f}")


# ## Entraînement : prédire l'accord joué
# Évaluation en deux temps : (1) sur des accords synthétiques construits avec les notes d'une **guitare jamais vue**, (2) sur de **vrais enregistrements GuitarSet** (joueur jamais vu).


from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
import joblib
import pandas as pd

N_TRAIN_RECORDINGS = 8     # enregistrements synthétiques d'entraînement (graines 0..N-1)
N_TEST_RECORDINGS = 3      # enregistrements de test (graines 100..), construits avec la banque de la guitare de test
REPEATS = 4                # répétitions de chaque accord dans un enregistrement

def NormalizeFeatures(X):
    """Indépendant du volume : chaque fenêtre est divisée par son maximum, puis compression logarithmique -> [0, 1].
    (Le script live doit utiliser exactement la même fonction ET les mêmes descripteurs de bande : CENTS, reduce='max'.)"""
    X = X / (X.max(axis=1, keepdims=True) + 1e-9)
    return np.log10(X + 1e-3) / 3 + 1

def MakeChordSet(bank, seeds, repeats=REPEATS, noise_range=(0.001, 0.02)):
    """Un enregistrement synthétique d'accords par graine (mixages, voicings, réverbération et bruit différents)."""
    Xs, ys = [], []
    for s in seeds:
        noise = np.random.default_rng(10_000 + s).uniform(*noise_range)
        X, y, *_ = BuildChordDataset(bank, repeats=repeats, seed=s, noise=noise)
        Xs.append(X); ys.append(y)
    X = NormalizeFeatures(np.vstack(Xs))
    y = np.array([ChordLabelName(c) for c in np.concatenate(ys)])
    return X, y

def ChordLabelName(c):
    return "silence" if c == SILENCE else CHORD_NAMES[c]

X_train, y_train = MakeChordSet(BANK_TRAIN, range(0, N_TRAIN_RECORDINGS))                       # banque d'entraînement
X_test, y_test = MakeChordSet(BANK_TEST, range(100, 100 + N_TEST_RECORDINGS))                   # banque de test : guitare jamais vue
print(X_train.shape, X_test.shape)

def NewModel():
    return MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400,
                         early_stopping=True, random_state=0)

def Report(y_true, y_pred):
    """Mesures sur les fenêtres d'accord uniquement (le silence est facile et gonflerait le score).
    `mode_si_racine_ok` = part des erreurs de mode (maj <-> min) quand la fondamentale est bonne."""
    m = y_true != "silence"
    yt, yp = y_true[m], y_pred[m]
    root = lambda a: np.array([x.split(":")[0] if ":" in x else "?" for x in a])
    mode = lambda a: np.array([x.split(":")[1] if ":" in x else "?" for x in a])
    root_ok = root(yt) == root(yp)
    return {
        "précision": np.mean(yt == yp),
        "F1 macro": f1_score(yt, yp, average="macro"),
        "racine juste": root_ok.mean(),
        "erreur de mode | racine juste": np.mean(mode(yt)[root_ok] != mode(yp)[root_ok]),
    }

clf = NewModel().fit(X_train, y_train)
pred = clf.predict(X_test)
print({k: round(float(v), 3) for k, v in Report(y_test, pred).items()})


# ## Test croisé IDMT synthétique <-> GuitarSet
# Les deux jeux sont étiquetés avec les mêmes 24 classes (`C:maj`... `B:min`). On croise : entraînement sur IDMT synthétique, sur GuitarSet, ou sur les deux ; test sur des accords synthétiques d'une guitare inconnue et sur le joueur `05` de GuitarSet.
# Les résultats sont sur les fenêtres d'accord uniquement ; pour les modèles qui ont une classe `silence`, prédire `silence` compte comme une erreur.


GUITARSET_HOME = Path("bonData")                         # même dossier que dataset_commun.py
GS_CACHE = Path("guitarset_features_idmt_pipeline.npz")  # évite de recalculer les descripteurs
GS_TEST_PLAYER = "05"
NO_THIRD = ("sus", "5", "1")                             # pas de tierce -> impossible à étiqueter maj / min
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}

def SimplifyChord(label):
    """Étiquette GuitarSet (Harte) -> 'ROOT:maj' / 'ROOT:min', ou None (N, sus, power chords, racine inconnue)."""
    if label == "N":
        return None
    note, _, quality = label.partition(":")
    note = FLATS.get(note, note)
    base = quality.split("/")[0]
    if note not in ROOT_NAMES or base.startswith(NO_THIRD):
        return None
    return f"{note}:" + ("min" if base.startswith(("min", "hdim", "dim")) else "maj")

def GuitarSetLabels(n_windows, window_size, hop, intervals, labels, sr=SAMPLING_FREQ):
    """Étiquette de chaque fenêtre ENTIÈREMENT contenue dans un segment d'accord (None sinon)."""
    out = np.full(n_windows, None, dtype=object)
    t0 = np.arange(n_windows) * hop / sr
    t1 = t0 + window_size / sr
    for i in range(n_windows):
        inside = np.where((intervals[:, 0] <= t0[i]) & (intervals[:, 1] >= t1[i]))[0]
        if len(inside):
            out[i] = SimplifyChord(labels[inside[0]])
    return out

def BuildGuitarSetFeatures(data_home=GUITARSET_HOME, cache=GS_CACHE):
    """Fenêtres GuitarSet (excerpts 'comp', micro) avec EXACTEMENT les mêmes descripteurs que les accords synthétiques."""
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"], d["player"]
    import mirdata
    gs = mirdata.initialize("guitarset", data_home=str(data_home))
    gs.download(["index"])
    comp = [t for t in gs.load_tracks().values() if t.mode == "comp"]
    ws, hop = int(WINDOW_SEC * SAMPLING_FREQ), int(HOP_SEC * SAMPLING_FREQ)
    Xs, ys, ps = [], [], []
    for i, t in enumerate(comp, 1):
        print(f"[{i}/{len(comp)}] {t.track_id}")
        audio, _ = DataLoader(t.audio_mic_path)
        wins = SeperateInWindows(audio, ws, hop)
        lab = GuitarSetLabels(len(wins), ws, hop, t.inferred_chords.intervals, np.asarray(t.inferred_chords.labels))
        keep = np.array([l is not None for l in lab])
        if not keep.any():
            continue
        Xs.append(WindowFeatures(wins, NOTE_FREQS, cents=CENTS, indices=np.where(keep)[0]))
        ys += list(lab[keep]); ps += [t.player_id] * int(keep.sum())
    X, y, p = np.vstack(Xs), np.array(ys), np.array(ps)
    np.savez(cache, X=X, y=y, player=p)
    return X, y, p

if GUITARSET_HOME.exists() or GS_CACHE.exists():
    X_gs_raw, y_gs, player_gs = BuildGuitarSetFeatures()
    X_gs = NormalizeFeatures(X_gs_raw)
    tr, te = player_gs != GS_TEST_PLAYER, player_gs == GS_TEST_PLAYER
    print(f"GuitarSet : {len(y_gs)} fenêtres, joueurs {sorted(set(player_gs))}, test = joueur {GS_TEST_PLAYER} ({te.sum()} fenêtres)")

    models = {
        "IDMT synthétique":  (X_train, y_train),
        "GuitarSet":         (X_gs[tr], y_gs[tr]),
        "IDMT + GuitarSet":  (np.vstack([X_train, X_gs[tr]]), np.concatenate([y_train, y_gs[tr]])),
    }
    tests = {
        "IDMT, guitare inconnue": (X_test, y_test),
        f"GuitarSet, joueur {GS_TEST_PLAYER}": (X_gs[te], y_gs[te]),
    }
    rows = []
    for mname, (Xa, ya) in models.items():
        m = clf if mname == "IDMT synthétique" else NewModel().fit(Xa, ya)
        for tname, (Xt, yt) in tests.items():
            rows.append({"entraînement": mname, "test": tname, **{k: round(float(v), 3) for k, v in Report(yt, m.predict(Xt)).items()}})
    results_cross = pd.DataFrame(rows)
    print(results_cross.to_string(index=False))
    results_cross.to_csv("resultats_croises_idmt_guitarset.csv", index=False)
else:
    print(f"{GUITARSET_HOME} introuvable : section GuitarSet ignorée (télécharger avec dataset_commun.py / mirdata).")


# ## Modèle final


# Modèle final : réentraîné sur tous les accords synthétiques (train + test) APRÈS l'évaluation ci-dessus
# (les chiffres rapportés viennent des modèles entraînés sans les données de test), puis sauvegardé avec ses paramètres.
final = NewModel().fit(np.vstack([X_train, X_test]), np.concatenate([y_train, y_test]))
joblib.dump({
    "model": final,
    "window_sec": WINDOW_SEC, "hop_sec": HOP_SEC, "pad_factor": 2,
    "cents": CENTS, "band_reduce": "max",           # NOUVEAU : le script live doit calculer les mêmes bandes (plus un bin unique)
    "sr": SAMPLING_FREQ, "note_freqs": NOTE_FREQS.tolist(),
}, "chord_model.joblib")
print("modèle sauvegardé : chord_model.joblib  | classes :", [str(c) for c in final.classes_])