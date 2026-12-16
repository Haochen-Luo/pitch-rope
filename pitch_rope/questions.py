"""Question wordings of the 17 pitch tasks.

``QUESTIONS`` holds the two stored prompts per task (the wording an item is evaluated with, indexed by ``item["q"]``).
During training one wording per item and step is drawn from the stored prompt, the hand-written paraphrases
(``PARA`` / ``PARA_FMT``) and the wide pool ``generated`` (lead-in x question x answer-format instruction); every
paraphrase asks for the same answer format as the stored prompt it stands in for. ``HELD`` lists further wordings that
are never trained on; they are used only to read out and consolidate the question switch. None of these sentences is
taken from an external benchmark.
"""

from __future__ import annotations

from typing import Dict, List

EXTRA_TASKS = ["seq_count", "note_pitch", "seq_pitches", "chord_pitches"]  # counting / note-naming tasks

QUESTIONS = {
    "interval": [
        "The clip has two notes. How many semitones is the second note above or below the first? "
        "Answer with a signed integer such as +4, -7 or 0.",
        "Two notes are played. Give the interval from the first note to the second in semitones, "
        "as a signed integer (for example +3 or -5).",
    ],
    "contour": [
        "The clip is a short melody. List the interval in semitones between each pair of consecutive notes, "
        "separated by spaces, for example: +2 +2 -4 +5.",
        "Listen to the melody and write the semitone steps between consecutive notes, separated by spaces "
        "(for example: -1 +3 +2 -4).",
    ],
    "same_diff": [
        "The clip contains two short melodies separated by a pause. Is the second melody the same tune as the first, "
        "possibly played in a different key? Answer with the letter A if it is the same tune, or B if it is a different tune.",
        "Two melodies are played one after the other. Ignoring any change of key, are they the same tune? "
        "Answer A for same or B for different.",
    ],
    "transpose": [
        "The clip contains a melody followed, after a pause, by the same melody played again, possibly in a different key. "
        "By how many semitones is the second version shifted? Answer with a signed integer such as +3, -5 or 0.",
        "A melody is played twice; the second time it may be transposed. Give the transposition in semitones "
        "as a signed integer (for example +2, -4 or 0).",
    ],
}
QUESTIONS.update({  # timbre / rhythm retention, register band (height), joint same-yet-different
    "timbre_same": ["Two sounds are played one after the other. Are they played with the same timbre (the same instrument "
                    "or voice)? Answer A for the same timbre or B for a different timbre.",
                    "Listen to the two sounds. Same instrument or different instrument? Answer A for same, B for different."],
    "timbre_id": ["Which kind of sound is this: sine, saw, square, or vowel? Answer with one word.",
                  "Name the timbre of this sound. Choose one word from: sine, saw, square, vowel."],
    "rhythm_faster": ["Two rhythms are played one after the other. Which one is faster? Answer A for the first or B for the second.",
                      "Two pulse trains are played. Answer A if the first one has the faster pulse, or B if the second one does."],
    "register_band": ["Is this melody in a low, middle, or high register? Answer with one word: low, middle, or high.",
                      "Listen to the melody and say whether it sits low, middle, or high in pitch. Answer with one word."],
    "same_diff_register": ["Two melodies are played with a pause between them. Is the second the same tune as the first, "
                           "possibly in another key (A for same, B for different)? And is the second one higher or lower "
                           "than the first? Answer with the letter and the word, for example: A higher.",
                           "Two melodies are played. Give two answers: A if the second is the same tune (any key) or B if "
                           "not, then higher or lower for where the second sits relative to the first. Example: B lower."],
})
QUESTIONS.update({  # polyphony, synthesised in each split's own register / timbres / tuning
    "chord_quality": ["What is the quality of this chord? Answer with its name only, for example: major, minor, diminished, "
                      "augmented, dominant seventh, major seventh, minor seventh, half diminished, sus2, or sus4.",
                      "Name the chord type you hear (major, minor, diminished, augmented, dominant seventh, major seventh, "
                      "minor seventh, half diminished, sus2, sus4). Reply with the name only."],
    "dyad_simul": ["Two notes sound at the same time. How many semitones apart are they? Answer with a number.",
                   "Listen to the two simultaneous notes. What is the interval between them in semitones? Reply with a number."],
    "chord_count": ["How many different notes sound at the same time in this clip? Answer with a number.",
                    "Count the distinct pitches played together. Reply with a number."],
    "prog_same": ["Two chord progressions are played with a pause between them. Is the second the same progression as the "
                  "first, possibly in a different key? Answer A if it is the same, or B if it is different.",
                  "Ignoring any change of key, are these two chord progressions the same? Answer A for same or B for different."],
})


QUESTIONS.update({  # extra tasks: counting and note naming
    "seq_count": ["How many notes are played one after another in this clip? Count repeated notes separately. "
                  "Answer with a number.",
                  "Count the notes in this melody, including repeated notes of the same pitch. Reply with a number."],
    "note_pitch": ["What note is played? Answer with its scientific pitch name, using sharps, for example C4, F#3 or A4.",
                   "Name the pitch of this note as a letter, an optional sharp and an octave number (middle C is C4), "
                   "for example G#3.",
                   "What is the MIDI note number of this note? Middle C is 60. Answer with a number.",
                   "Give the MIDI number of the pitch you hear (A4 = 69). Reply with a number only.",
                   "Which fixed-do syllable is this note? Answer with one of: do, do#, re, re#, mi, fa, fa#, sol, sol#, "
                   "la, la#, si.",
                   "Name the note in fixed do (do = C), using sharps: do, do#, re, re#, mi, fa, fa#, sol, sol#, la, la#, "
                   "si. Reply with the syllable only."],
    "seq_pitches": ["A few notes are played one after another. Write the scientific pitch name of each note in order, "
                    "separated by spaces, for example: C4 E4 G4.",
                    "List the notes of this melody in order as pitch names with octave numbers (middle C is C4), "
                    "separated by spaces.",
                    "A few notes are played one after another. Write the MIDI number of each note in order, separated "
                    "by spaces, for example: 60 64 67.",
                    "Give the MIDI note numbers of this melody in order (middle C is 60), separated by spaces."],
    "chord_pitches": ["Several notes sound together. Name each note from lowest to highest with its scientific pitch "
                      "name, separated by spaces, for example: C4 E4 G4.",
                      "List the pitches in this chord from the bottom up as note names with octave numbers (middle C "
                      "is C4), separated by spaces.",
                      "Several notes sound together. Give the MIDI number of each note from lowest to highest, "
                      "separated by spaces, for example: 48 55 64.",
                      "Give the MIDI note numbers of this chord from the lowest note up (middle C is 60), separated by "
                      "spaces."],
})
FORMATS = {"note_pitch": ["spn", "spn", "midi", "midi", "solfege", "solfege"],
           "seq_pitches": ["spn", "spn", "midi", "midi"], "chord_pitches": ["spn", "spn", "midi", "midi"]}

PARA: Dict[str, List[str]] = {
    "interval": [
        "How far apart in pitch are the two notes you hear? Give the distance in semitones as a signed integer.",
        "Listen to the pair of notes and tell me the size of the jump from the first to the second in half steps, "
        "as a signed integer (+ for up, - for down).",
        "What is the melodic interval between these two tones, counted in semitones? Reply with a signed integer.",
        "By how many semitones is the second tone higher or lower than the first? Answer with a signed integer.",
        "Measure the pitch distance from note one to note two in half steps and give it as a signed integer.",
    ],
    "contour": [
        "Write out the melodic steps of this tune as signed semitone intervals between neighbouring notes, separated by spaces.",
        "For each move from one note to the next in this melody, give the change in semitones as a signed integer; "
        "separate the numbers with spaces.",
        "Transcribe the melody as a chain of signed semitone intervals, separated by spaces.",
        "How does the pitch move from note to note in this phrase? List every step in half steps as signed integers "
        "separated by spaces.",
        "Describe the shape of the melody by listing the signed semitone interval between each successive pair of notes, "
        "separated by spaces.",
    ],
    "same_diff": [
        "You will hear two phrases. Do they have the same melody, even if one starts on a different note? "
        "Answer A for the same melody or B for a different melody.",
        "Is the second phrase a transposed copy of the first, or a different melody? Reply A (same tune) or B (different tune).",
        "Compare the two tunes. Are their melodies identical apart from the key? Answer A for identical, B for not identical.",
        "Do the two excerpts play the same sequence of intervals? Answer A for yes or B for no.",
        "Are these two melodies the same tune, ignoring the key? A. Yes B. No. Answer with the letter.",
    ],
    "transpose": [
        "The tune is repeated at a different pitch level. How many semitones higher or lower is the repeat? "
        "Answer with a signed integer.",
        "By what interval, in half steps, has the melody been moved the second time it is played? Give a signed integer.",
        "A phrase is heard twice. State the key shift between the two hearings as a signed number of semitones.",
        "How far was the melody transposed on its second playing? Answer in semitones with a sign, for example +3 or -5.",
        "Find the transposition between the first and the second statement of the melody, in half steps, as a signed integer.",
    ],
    "timbre_same": [
        "Do the two sounds come from the same instrument? A for the same instrument, B for different instruments.",
        "Compare the tone colour of the two sounds. Answer A if it is the same or B if it is different.",
        "Are both sounds produced by the same kind of sound source? A = yes, B = no.",
        "Is the second sound played on the same instrument as the first? Reply A (same) or B (different).",
        "Two clips in a row: is the timbre unchanged (A) or changed (B)?",
    ],
    "timbre_id": [
        "What type of waveform or voice produces this sound: sine, saw, square, or vowel? Answer with one word.",
        "Identify the timbre you hear. One word: sine, saw, square, or vowel.",
        "Which sound source is this? Choose one word from sine, saw, square, vowel.",
        "Tell me the kind of tone colour of this clip in one word (sine, saw, square or vowel).",
        "Classify the sound as sine, saw, square, or vowel. Reply with that word only.",
    ],
    "rhythm_faster": [
        "Which of the two rhythms has the quicker pulse? A for the first, B for the second.",
        "Compare the tempo of the two patterns. Which is faster? Answer A (first) or B (second).",
        "Two click patterns are heard. Is the first (A) or the second (B) at the higher speed?",
        "Which pulse train moves along faster, the first one (A) or the second one (B)?",
        "Decide which rhythm is played at a faster tempo: A = first, B = second.",
    ],
    "register_band": [
        "In which pitch range does this melody lie: low, middle, or high? Answer with one word.",
        "Would you call the register of this tune low, middle, or high? One word.",
        "How high is this melody pitched overall? Answer low, middle, or high.",
        "Classify the pitch register of the melody as low, middle, or high. Reply with one word.",
        "Is the tune played in the low range, the middle range, or the high range? Answer low, middle, or high.",
    ],
    "same_diff_register": [
        "Compare the two melodies: same tune in any key (A) or not (B), and is the second one pitched higher or lower? "
        "Answer with the letter and the word, like: A lower.",
        "First give A if the two phrases share the same melody or B if they do not; then say whether the second sits "
        "higher or lower in pitch. Example: B higher.",
        "Are the two tunes the same apart from key (A = yes, B = no)? Also tell me if the second is higher or lower than "
        "the first. Answer with the letter and the word.",
        "Give a letter and a word: the letter A if the second melody matches the first in any key, otherwise B; the word "
        "higher or lower for the pitch level of the second.",
        "Two phrases are heard. Same melody (A) or different (B)? Is the second in a higher or a lower register than the "
        "first? Reply for example: A higher.",
    ],
    "chord_quality": [
        "What type of chord is this? Give only its name (major, minor, diminished, augmented, dominant seventh, major "
        "seventh, minor seventh, half diminished, sus2, sus4).",
        "Identify the quality of the chord you hear. Answer with the name only, such as major, minor seventh or sus4.",
        "Which chord quality is sounding: major, minor, diminished, augmented, dominant seventh, major seventh, minor "
        "seventh, half diminished, sus2, or sus4? Name it.",
        "Classify this chord by its quality and reply with the name of the quality only.",
        "Tell me the kind of harmony in this clip, for example major, half diminished or sus2. Name only.",
    ],
    "dyad_simul": [
        "What interval do the two simultaneous notes form, in semitones? Answer with a number.",
        "Two pitches are sounded together. Give the distance between them in half steps as a number.",
        "How wide is the harmonic interval in this clip? Answer with a number of semitones.",
        "Measure the gap between the two notes heard at once, in semitones. Reply with a number.",
        "The clip is a two-note chord. How many semitones separate its notes? Answer with a number.",
    ],
    "chord_count": [
        "How many notes does this chord contain? Answer with a number.",
        "Count the pitches that are sounding together in this clip and reply with a number.",
        "How many distinct tones do you hear at once? Reply with a number.",
        "Tell me the number of different notes in this chord.",
        "How many voices sound simultaneously here? Answer with a number.",
    ],
    "prog_same": [
        "Do the two chord sequences have the same harmony, apart from a possible change of key? A for same, B for different.",
        "Is the second chord progression a transposition of the first (A), or a different progression (B)?",
        "Compare the two series of chords. Same progression in any key? Answer A (yes) or B (no).",
        "Two harmonic progressions are heard. Are they identical up to transposition? A = identical, B = not.",
        "Are the chords in the second sequence the same as in the first, allowing for a key change? Reply A for same or B "
        "for different.",
    ],
    "seq_count": [
        "How many notes does this melody have? Count repeated pitches as separate notes. Answer with a number.",
        "Count the note onsets in this tune, repeated notes included, and reply with a number.",
        "Tell me the number of notes played in sequence in this clip, counting repeats separately.",
        "How many tones are heard one after another here, repeated ones included? Reply with a number.",
        "What is the length of this melody in notes (repeats count)? Answer with a number.",
    ],
}
PARA_FMT: Dict[str, Dict[str, List[str]]] = {
    "note_pitch": {
        "spn": ["Which note is this? Give the note name with its octave, using sharps, for example D4.",
                "What is the name of the note being played (letter, sharp if needed, octave number; middle C is C4)?",
                "What pitch do you hear? Answer in scientific pitch notation with sharps, such as A#3."],
        "midi": ["Identify the pitch of the tone as a MIDI note number (middle C is 60). Reply with a number.",
                 "Which MIDI number corresponds to this note? A4 is 69. Answer with a number only."],
        "solfege": ["Tell me the fixed-do syllable of this pitch, using sharps: do, do#, re, re#, mi, fa, fa#, sol, sol#, la, "
                    "la#, si.",
                    "Which solfege syllable in fixed do (do = C) matches this note? Use sharps and reply with the syllable only."],
    },
    "seq_pitches": {
        "spn": ["Name every note of this melody in order, with octave numbers (middle C is C4), separated by spaces.",
                "Transcribe the tune as scientific pitch names in order, separated by spaces, for example: D4 F#4 A4.",
                "Write down the melody as note names with octaves from the first note to the last, separated by spaces."],
        "midi": ["What are the pitches of the notes played one after another? Give their MIDI numbers in order, separated "
                 "by spaces.",
                 "List the MIDI pitches of this phrase in the order they are played (middle C is 60), separated by spaces."],
    },
    "chord_pitches": {
        "spn": ["Which notes make up this chord? Name them from the lowest to the highest with octave numbers, separated "
                "by spaces.",
                "Spell the chord: give the scientific pitch name of every note, bottom to top, separated by spaces.",
                "Name all the notes you hear at once with their octaves (middle C is C4), starting from the lowest, "
                "separated by spaces."],
        "midi": ["What are the MIDI numbers of the notes sounding together, from low to high? Separate them with spaces.",
                 "Identify each pitch in the chord as a MIDI number and list them in ascending order, separated by spaces."],
    },
}
HELD: Dict[str, List[str]] = {
    "interval": ["Two tones in a row: what interval separates them? A signed semitone count, please.",
                 "Does the melody leap up or down between the two notes, and by how many half steps?",
                 "Identify the interval formed by the two consecutive pitches (in semitones)."],
    "contour": ["What is the sequence of pitch changes in this melody, in semitones?",
                "Give the up-and-down pattern of the tune as signed half-step counts between adjacent notes.",
                "Note by note, how many semitones does the melody rise or fall?"],
    "same_diff": ["Listen to both melodic phrases. Is the melody of the second one the same as the first? Options: A. Same B. Different.",
                  "Two short tunes follow each other. Decide whether they match melodically, regardless of key: A for a match, B for a mismatch.",
                  "Does the second excerpt repeat the first excerpt's melody? Choose A (yes) or B (no)."],
    "transpose": ["The same melody appears twice; what is the pitch offset of the second appearance in semitones?",
                  "Up or down, and by how many half steps, is the repetition of this tune shifted?",
                  "Compare the two statements of the theme and give the transposition interval (signed semitones)."],
    "timbre_same": ["Listen to both excerpts. Are they performed on the same instrument? A. Yes B. No.",
                    "Does the sound quality (timbre) match between the two sounds? Answer A if it matches, B if it does not.",
                    "Same voice or a different voice in the two sounds? A for same, B for different."],
    "timbre_id": ["Which instrument or sound source is playing in this clip?",
                  "What does this sound like: a pure sine tone, a sawtooth, a square wave, or a sung vowel?",
                  "Name the kind of sound you are hearing."],
    "rhythm_faster": ["Listen to the two rhythmic patterns. Which one has the faster beat? A. The first B. The second.",
                      "Is the tempo of the second rhythm faster or slower than the first? Answer A if the first is faster, B if the second is faster.",
                      "Which excerpt is quicker in tempo? Choose A or B."],
    "register_band": ["Tell me whether these notes are low-pitched, mid-range, or high-pitched.",
                      "What register is the melody in? Options: low, middle, high.",
                      "Roughly where on the keyboard does this melody sit: low, middle, or high?"],
    "same_diff_register": ["Is the second melody a copy of the first (A) or a new melody (B), and has it moved up or down in pitch? Reply for example 'B higher'.",
                           "Decide two things about the pair of tunes: identical melody or not (A / B), and whether the second one lies higher or lower.",
                           "Same tune? (A yes, B no.) Higher or lower the second time? Answer with both."],
    "chord_quality": ["Listen to the chord. Is it a major chord or a minor chord?",
                      "What chord type do these simultaneous notes form?",
                      "Name the harmony: which kind of triad or seventh chord is being played?"],
    "dyad_simul": ["Identify the harmonic interval between the two notes played at the same time (in semitones).",
                   "A dyad is played. What is its size in half steps?",
                   "Two tones sound simultaneously; how far apart are they in pitch?"],
    "chord_count": ["How many pitches make up the chord you hear?",
                    "Count the number of notes played at the same time.",
                    "Is this a single note, a dyad, a triad or a larger chord? Give the number of distinct pitches."],
    "prog_same": ["Listen to both chord progressions. Is the harmony the same in the two? A. Same B. Different.",
                  "Does the second progression follow the same chord pattern as the first? Choose A for yes, B for no.",
                  "Two sets of chords are played. Decide whether they are the same progression (A) or not (B)."],
    "seq_count": ["How many separate notes are played in this clip?",
                  "Count how many notes the melody contains.",
                  "Give the total number of notes in the phrase you hear."],
    "note_pitch": ["Name the note you hear, e.g. C4 or F#3. Reply with ONLY the note name.",
                   "What is the MIDI pitch of this tone? Reply with ONLY the integer.",
                   "Which pitch class and octave does this sound have?"],
    "seq_pitches": ["Which notes are played in this sequence? Give their names in order.",
                    "Transcribe the pitches of the melody (note names with octaves).",
                    "Spell out the melody as MIDI numbers, first note to last."],
    "chord_pitches": ["List the notes of the chord you hear, e.g. C4 E4 G4.",
                      "What pitches are sounding simultaneously? Give note names from low to high.",
                      "Transcribe this chord as MIDI note numbers in ascending order."],
}
ABS_TASKS = ("note_pitch", "seq_pitches", "chord_pitches", "register_band", "same_diff_register")  # need absolute pitch

# Wide wording pool: lead-in x question x answer-format instruction, 60+ combinations per task and answer format. The
# answer format of every combination is that of the stored prompt.
LEADS = ["", "", "Listen carefully. ", "Here is a short audio clip. ", "Please listen to the clip. ", "Listen to the recording. "]
_SIGNED = ["Answer with a signed integer such as +4, -7 or 0.", "Reply with a signed integer only (+ for up, - for down).",
           "Give one signed whole number, for example +3 or -5."]
_NUM = ["Answer with a number.", "Reply with a number only.", "Give one whole number."]
_AB_SAME = ["Answer A if they are the same, or B if they are different.", "Reply with the letter A for same or B for different.",
            "Answer with one letter: A = same, B = different."]
GEN = {
    "interval": (["What is the interval from the first note to the second, in semitones?",
                  "How many semitones does the pitch move between the two notes?",
                  "Two notes are played in a row. How far is the second from the first, in half steps?",
                  "By how many semitones does the second note differ from the first?",
                  "How large is the step from the first tone to the second, measured in semitones?"], _SIGNED),
    "contour": (["What are the semitone steps between consecutive notes of this melody?",
                 "How does the melody move from each note to the next, in semitones?",
                 "Give the interval between every pair of neighbouring notes in this tune, in half steps.",
                 "Trace the melody note by note: by how many semitones does each step go up or down?"],
                ["Answer with signed integers separated by spaces, for example: +2 +2 -4 +5.",
                 "Write the signed numbers in order, separated by spaces (for example: -1 +3 +2 -4).",
                 "Reply with a space-separated list of signed integers only."]),
    "same_diff": (["Two melodies are played with a pause between them. Is the second the same tune as the first, even if it is in a different key?",
                   "Do the two melodies you hear have the same tune, ignoring any transposition?",
                   "Is the second melody the same as the first one apart from a possible change of key?",
                   "Compare the two tunes: are they the same melody, possibly at a different pitch level?",
                   "Are the two melodic phrases the same tune or different tunes, whatever key each is in?"], _AB_SAME),
    "transpose": (["A melody is played twice, the second time possibly in another key. By how many semitones is the second version shifted?",
                   "The same tune is heard two times. What is the transposition of the second hearing relative to the first, in semitones?",
                   "How many half steps up or down is the repeat of this melody compared with its first statement?",
                   "The melody comes back at a different pitch level. How far has it moved, in semitones?"], _SIGNED),
    "timbre_same": (["Two sounds are played one after the other. Do they have the same timbre?",
                     "Are the two sounds played by the same instrument or voice?",
                     "Is the tone colour of the second sound the same as that of the first?",
                     "Compare the two sounds: the same kind of sound source, or a different one?"],
                    ["Answer A for the same timbre or B for a different timbre.", "Reply with the letter A (same) or B (different).",
                     "Answer with one letter: A = same, B = different."]),
    "timbre_id": (["Which kind of sound is this?", "What is the timbre of this sound?", "Which type of sound source do you hear?",
                   "What kind of tone is this?"],
                  ["Choose one word from: sine, saw, square, vowel.", "Answer with one word: sine, saw, square, or vowel.",
                   "Reply with exactly one of these words: sine, saw, square, vowel."]),
    "rhythm_faster": (["Two rhythms are played one after the other. Which one is faster?",
                       "Which of the two pulse patterns has the faster pulse?",
                       "Two patterns of clicks are heard. Which has the quicker tempo?",
                       "Compare the speed of the two rhythms: which one is faster?"],
                      ["Answer A for the first or B for the second.", "Reply with the letter A (first) or B (second).",
                       "Answer with one letter: A = the first, B = the second."]),
    "register_band": (["Is this melody in a low, middle, or high register?", "Where does this melody sit in pitch: low, middle, or high?",
                       "Which register is this tune played in?", "How high is this melody overall?"],
                      ["Answer with one word: low, middle, or high.", "Reply with exactly one of: low, middle, high.",
                       "Choose one word from low, middle, high."]),
    "same_diff_register": (["Two melodies are played with a pause between them. Is the second the same tune as the first in any key (A) or a different tune (B), and is it higher or lower than the first?",
                            "Compare the two melodies. First: same tune apart from key (A) or not (B)? Second: does the second one sit higher or lower?",
                            "Are the two tunes the same melody (A) or different (B), and is the second pitched higher or lower than the first?"],
                           ["Answer with the letter and the word, for example: A higher.",
                            "Reply in the form: letter, then higher or lower (for example: B lower).",
                            "Give the letter followed by higher or lower, such as: A lower."]),
    "chord_quality": (["What is the quality of this chord?", "Which type of chord do you hear?", "What kind of chord is being played?",
                       "Identify the chord quality of these simultaneous notes."],
                      ["Answer with its name only: major, minor, diminished, augmented, dominant seventh, major seventh, minor seventh, half diminished, sus2, or sus4.",
                       "Choose one of: major, minor, diminished, augmented, dominant seventh, major seventh, minor seventh, half diminished, sus2, sus4. Reply with the name only.",
                       "Reply with the quality name only (for example: minor seventh)."]),
    "dyad_simul": (["Two notes sound at the same time. How many semitones apart are they?",
                    "What is the interval between the two simultaneous notes, in semitones?",
                    "How wide is the gap between the two notes that sound together, in half steps?",
                    "Two pitches are heard at once. How far apart are they in semitones?"], _NUM),
    "chord_count": (["How many different notes sound at the same time in this clip?", "How many distinct pitches are played together?",
                     "Count the notes of this chord.", "How many pitches do you hear at once?"], _NUM),
    "prog_same": (["Two chord progressions are played with a pause between them. Is the second the same progression as the first, possibly in a different key?",
                   "Ignoring any change of key, are the two chord progressions the same?",
                   "Do the two series of chords follow the same progression, apart from transposition?",
                   "Is the second chord sequence the same as the first one in another key, or a different sequence?"], _AB_SAME),
    "seq_count": (["How many notes are played one after another in this clip? Count repeated notes separately.",
                   "Count the notes of this melody, including repeats of the same pitch.",
                   "How many notes does the melody contain, counting every repeated note?",
                   "How many note onsets do you hear in this tune (repeats included)?"], _NUM),
}
_NOTE_Q = ["What note is played?", "Which pitch is this?", "Name the note you hear.", "What is the pitch of this tone?"]
_SEQ_Q = ["A few notes are played one after another. What are they?", "Which notes make up this melody, in order?",
          "Name the notes of this tune from first to last.", "Transcribe the pitches of this short melody."]
_CHORD_Q = ["Several notes sound together. Which notes are they?", "Which pitches make up this chord?",
            "Name every note of the chord you hear.", "What are the notes that sound at the same time?"]
GEN_FMT = {
    "note_pitch": (_NOTE_Q, {
        "spn": ["Answer with its scientific pitch name, using sharps, for example C4, F#3 or A4.",
                "Reply with the note name and octave number only, using sharps (middle C is C4).",
                "Give the letter, an optional sharp and the octave, such as G#3."],
        "midi": ["Answer with its MIDI note number (middle C is 60).", "Reply with the MIDI number only (A4 = 69).",
                 "Give the MIDI note number as a whole number."],
        "solfege": ["Answer with its fixed-do syllable, using sharps: do, do#, re, re#, mi, fa, fa#, sol, sol#, la, la#, si.",
                    "Reply with the fixed-do syllable only (do = C), with a sharp if needed.",
                    "Give one of: do, do#, re, re#, mi, fa, fa#, sol, sol#, la, la#, si."]}),
    "seq_pitches": (_SEQ_Q, {
        "spn": ["Write the scientific pitch name of each note in order, separated by spaces, for example: C4 E4 G4.",
                "Reply with note names and octave numbers (middle C is C4), using sharps, separated by spaces.",
                "Give the note names with octaves in order, separated by spaces."],
        "midi": ["Write the MIDI number of each note in order, separated by spaces, for example: 60 64 67.",
                 "Reply with the MIDI note numbers in order (middle C is 60), separated by spaces.",
                 "Give the MIDI numbers only, in order, separated by spaces."]}),
    "chord_pitches": (_CHORD_Q, {
        "spn": ["Name each note from lowest to highest with its scientific pitch name, separated by spaces, for example: C4 E4 G4.",
                "Reply with note names and octave numbers from the bottom up (middle C is C4), using sharps, separated by spaces.",
                "List the note names with octaves from low to high, separated by spaces."],
        "midi": ["Give the MIDI number of each note from lowest to highest, separated by spaces, for example: 48 55 64.",
                 "Reply with the MIDI note numbers from the lowest note up (middle C is 60), separated by spaces.",
                 "List the MIDI numbers only, from low to high, separated by spaces."]}),
}


def generated(it: Dict) -> List[str]:
    """Wide pool: every lead-in x question x format instruction for this item's task and answer format."""
    task = it["task"]
    if task in GEN_FMT:
        cores, fmts = GEN_FMT[task][0], GEN_FMT[task][1][FORMATS[task][it["q"]]]
    elif task in GEN:
        cores, fmts = GEN[task]
    else:
        return []
    return sorted({lead + c + " " + f for lead in LEADS for c in cores for f in fmts})


def train_pool(it: Dict) -> List[str]:
    """The stored prompt of this item, the paraphrases that ask for the same answer format, and the wide pool."""
    task = it["task"]
    base = QUESTIONS[task][it["q"]]
    pool = [base] + (PARA_FMT[task][FORMATS[task][it["q"]]] if task in PARA_FMT else PARA.get(task, []))
    return pool + [q for q in generated(it) if q not in pool]


def sample(it: Dict, rng) -> str:
    """One training wording for this item."""
    pool = train_pool(it)
    return pool[int(rng.integers(len(pool)))]


def item_question(it: Dict) -> str:
    """The question text an item is asked with: a drawn paraphrase, its stored prompt, or a replay prompt."""
    if it.get("q_text"):
        return it["q_text"]
    if "task" in it and "q" in it and it["task"] in QUESTIONS:
        return QUESTIONS[it["task"]][it["q"]]
    if "prompt" in it:  # replay items: exactly the text the model is given ("" for spoken questions)
        return it["prompt"] or ""
    return it.get("question") or ""


# Paired wordings of the four A / B tasks: scene sentence, neutral nouns, one content word, answer-format tail in eight
# styles. Never trained on; used only by consolidate.py to check that the question switch separates a melody question
# from an instrument question on unseen sentence frames.
_SCENES = ["Two {n} are played one after the other.", "Two {n} are played with a pause between them.",
           "The clip contains two {n} separated by a pause.", "Listen to the two {n}.", "You will hear two {n} in a row.",
           "Here are two {n}.", "Compare the two {n}.", ""]
_NEUTRAL = ["clips", "excerpts", "sounds", "recordings", "audio segments"]
_SD_Q = ["Is the {k} the same in both, or different?", "Do they have the same {k}?", "Same {k}, or a different one?",
         "Is it the same {k} both times?", "Does the second have the same {k} as the first?",
         "Is the {k} of the second the same as that of the first, or not?"]
_TAILS = ["Answer A for {a} or B for {b}.", "Answer with the letter A ({a}) or B ({b}).",
          "Reply with a single letter: A = {a}, B = {b}.", "Options: A. {A} B. {B}. Answer with the letter only.",
          "Respond with A for {a} and B for {b}. Give no explanation.",
          "Choose A ({a}) or B ({b}) and output just that letter, nothing else.",
          "Your reply must be exactly one letter, A for {a} or B for {b}, with no other words.",
          "A means {a}, B means {b}. Use only the letter in your answer and do not explain your choice."]
AB_TASKS = {  # task -> (own nouns, question sentences, optional qualifiers, (a, b) of the answer letters)
    "same_diff": (["melodies", "tunes", "phrases", "melodic phrases"], [q.format(k=k) for q in _SD_Q for k in ("melody", "tune")],
                  ["", " Ignore any change of key."], ("same", "different")),
    "prog_same": (["chord progressions", "series of chords", "chord sequences"],
                  [q.format(k=k) for q in _SD_Q for k in ("chord progression", "harmony", "sequence of chords")],
                  ["", " Ignore any change of key."], ("same", "different")),
    "timbre_same": (["sounds", "notes", "tones"], [q.format(k=k) for q in _SD_Q for k in ("instrument", "timbre", "tone colour")],
                    [""], ("same", "different")),
    "rhythm_faster": (["rhythms", "patterns", "pulse patterns"],
                      ["Which one is faster?", "Which of the two is faster?", "Which has the quicker tempo?",
                       "Which one has the faster pulse?", "Is the first or the second faster?"],
                      [""], ("the first", "the second")),
}


def _ab_parts(task: str):
    nouns, qs, quals, (a, b) = AB_TASKS[task]
    scenes = sorted({s.format(n=n) for s in _SCENES for n in _NEUTRAL + nouns})
    tails = [t.format(a=a, b=b, A=a[0].upper() + a[1:], B=b[0].upper() + b[1:]) for t in _TAILS]
    return scenes, qs, quals, tails


def ab_pool(task: str) -> List[str]:
    """Every paired wording of an A / B task (for checks)."""
    scenes, qs, quals, tails = _ab_parts(task)
    return [(s + " " if s else "") + q + u + " " + t for s in scenes for q in qs for u in quals for t in tails]


