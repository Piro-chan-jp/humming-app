import streamlit as st
import librosa
import numpy as np

st.title("鼻歌ドレミ変換アプリ")

uploaded_file = st.file_uploader(
    "鼻歌ファイルをアップロードしてください",
    type=["wav", "mp3"]
)

NOTE_NAMES = [
    "ド", "ド#", "レ", "レ#", "ミ", "ファ",
    "ファ#", "ソ", "ソ#", "ラ", "ラ#", "シ"
]


def hz_to_note(freq):
    if freq <= 0:
        return None

    midi = int(round(69 + 12 * np.log2(freq / 440.0)))
    note_index = midi % 12
    octave = midi // 12 - 1

    return f"{NOTE_NAMES[note_index]}{octave}"


if uploaded_file is not None:
    st.audio(uploaded_file)

    y, sr = librosa.load(uploaded_file, sr=None)

    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

    detected_notes = []

    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]

        if pitch > 0:
            note = hz_to_note(pitch)

            if note:
                detected_notes.append(note)

    simplified_notes = []

    prev = None

    for note in detected_notes:
        if note != prev:
            simplified_notes.append(note)
            prev = note

    st.subheader("検出された音")

    st.write(" → ".join(simplified_notes[:100]))