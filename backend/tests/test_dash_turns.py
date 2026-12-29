"""Whisper's dialogue dash, stretched words, and segment labels from words.

Gordon interview, 72:04 and 76:18: short replies ("— Да он гений.",
"— Missoni?") stayed under the other speaker, and "долларов 500-600, наверное."
went to the interviewer because its last word was aligned 4.4s long.
"""
from ml_worker.pipeline import (
    assign_speakers,
    clamp_stretched_words,
    relabel_dash_turns,
    split_segments_at_speaker_changes as split,
)


def _seg(words, speaker=None):
    """words: (text, start, end, speaker) tuples."""
    ws = []
    for text, start, end, spk in words:
        w = {'word': text, 'start': start, 'end': end}
        if spk is not None:
            w['speaker'] = spk
        ws.append(w)
    return {
        'start': ws[0]['start'],
        'end': ws[-1]['end'],
        'text': ' '.join(w['word'] for w in ws),
        'words': ws,
        'speaker': speaker or ws[0].get('speaker'),
    }


# ── a dash-led sentence gets a line of its own ──

def test_a_dash_led_sentence_is_cut_off_even_under_one_speaker():
    # 72:09 as pyannote labelled it: every word the guest's.
    seg = _seg([
        ('с', 0.0, 0.1, 'G'), ('миром...', 0.2, 0.5, 'G'),
        ('—', 0.6, 0.7, 'G'), ('Да', 0.7, 0.8, 'G'), ('он', 0.8, 0.9, 'G'),
        ('гений.', 0.9, 1.2, 'G'),
    ])
    out = split([seg])
    assert [(s['speaker'], s['text']) for s in out] == [
        ('G', 'с миром...'), ('G', '— Да он гений.')]


def test_a_dash_on_the_first_word_does_not_split():
    seg = _seg([('—', 0.0, 0.1, 'G'), ('Да.', 0.1, 0.3, 'G')])
    assert split([seg]) == [seg]


def test_a_dash_inside_a_sentence_does_not_split():
    seg = _seg([('Дудь', 0.0, 0.3, 'G'), ('—', 0.3, 0.4, 'G'),
                ('агент', 0.4, 0.7, 'G'), ('ФСБ.', 0.7, 1.0, 'G')])
    assert split([seg]) == [seg]


# ── a whole segment takes its words' speaker ──

def test_a_segment_takes_the_speaker_of_its_words():
    # 76:30: the words are the guest's, the time overlap said interviewer.
    seg = _seg([('долларов', 0.0, 0.4, 'G'), ('500-600,', 0.4, 0.8, 'G'),
                ('наверное.', 0.9, 5.3, 'G')], speaker='D')
    out = split([seg])
    assert len(out) == 1 and out[0]['speaker'] == 'G'
    assert seg['speaker'] == 'D'            # the input is not modified


def test_a_near_tie_keeps_the_segment_label():
    seg = _seg([('a', 0.0, 0.1, 'A'), ('b', 0.2, 0.3, 'A'),
                ('c', 0.4, 0.5, 'B'), ('d', 0.6, 0.7, 'B')], speaker='B')
    assert split([seg])[0]['speaker'] == 'B'


# ── relabel_dash_turns ──

def _line(text, speaker, t0, t1):
    words = text.split()
    step = (t1 - t0) / len(words)
    return _seg([(w, t0 + i * step, t0 + (i + 1) * step, speaker)
                 for i, w in enumerate(words)])


def _who(segs):
    return [(s['speaker'], s['text']) for s in segs]


def test_a_dash_reply_moves_to_the_speaker_heard_there():
    segs = [_line('Это вопросы к ним.', 'G', 0.0, 0.9),
            _line('— Missoni?', 'G', 0.9, 1.9),
            _line('— Да.', 'G', 1.9, 2.2)]
    turns = [(0.0, 2.3, 'G'), (1.2, 1.8, 'D')]
    assert _who(relabel_dash_turns(segs, turns)) == [
        ('G', 'Это вопросы к ним.'), ('D', '— Missoni?'), ('G', '— Да.')]


def test_the_next_speakers_first_syllable_does_not_move_a_line():
    # 76:24-76:29 as pyannote and alignment gave it. A window padded by 0.3s
    # caught "Он дорогой?" starting right after "— Да.", moved "Да", and every
    # dash-led line after it flipped in turn.
    segs = [
        _seg([('—', 4584.9, 4584.9, 'G'), ('Missoni?', 4585.4, 4585.9, 'G')]),
        _seg([('—', 4585.9, 4585.9, 'G'), ('Да.', 4586.0, 4586.2, 'G')]),
        _seg([('—', 4586.5, 4586.6, 'D'), ('Он', 4586.7, 4586.8, 'D'),
              ('дорогой?', 4586.8, 4587.1, 'D')]),
        _seg([('—', 4587.1, 4588.4, 'D'), ('Не', 4588.4, 4588.5, 'G'),
              ('помню.', 4588.6, 4588.9, 'G')], speaker='G'),
    ]
    turns = [(4578.86, 4584.97, 'G'), (4585.31, 4586.42, 'G'),
             (4586.42, 4587.09, 'D'), (4587.09, 4587.15, 'G'),
             (4587.15, 4587.18, 'D'), (4588.33, 4588.98, 'G')]
    assert _who(relabel_dash_turns(segs, turns)) == _who(segs)


def test_without_the_other_speaker_heard_nothing_moves():
    segs = [_line('Это вопросы к ним.', 'G', 0.0, 0.9),
            _line('— Missoni?', 'G', 0.9, 1.9)]
    turns = [(0.0, 2.3, 'G'), (10.0, 12.0, 'D')]
    assert _who(relabel_dash_turns(segs, turns)) == _who(segs)


def test_a_long_dash_line_is_left_to_the_diarizer():
    long = '— ' + ' '.join(['слово'] * 20) + '.'
    segs = [_line('Вопрос?', 'G', 0.0, 1.0), _line(long, 'G', 1.0, 8.0)]
    turns = [(0.0, 8.0, 'G'), (2.0, 3.0, 'D')]
    assert _who(relabel_dash_turns(segs, turns)) == _who(segs)


def test_a_dash_line_after_a_change_stays():
    segs = [_line('Вопрос?', 'D', 0.0, 1.0), _line('— Ответ.', 'G', 1.0, 2.0)]
    turns = [(0.0, 1.0, 'D'), (1.0, 2.0, 'G')]
    assert _who(relabel_dash_turns(segs, turns)) == _who(segs)


def test_no_diarization_turns_change_nothing():
    segs = [_line('А.', 'G', 0.0, 1.0), _line('— Б.', 'G', 1.0, 2.0)]
    assert _who(relabel_dash_turns(segs, [])) == _who(segs)


# ── stretched words ──

def test_a_stretched_word_is_cut_back_in_the_copy_only():
    seg = _seg([('долларов', 0.0, 0.4, None), ('наверное.', 0.9, 5.3, None)])
    out = clamp_stretched_words([seg])[0]
    assert out['words'][1]['end'] == 0.9 + 1.2     # 8 letters x 0.15s
    assert out['end'] == 0.9 + 1.2
    assert seg['words'][1]['end'] == 5.3 and seg['end'] == 5.3


def test_a_dash_is_cut_to_a_moment():
    seg = _seg([('—', 0.0, 1.3, None), ('Не', 1.3, 1.4, None),
                ('помню.', 1.5, 1.8, None)])
    out = clamp_stretched_words([seg])[0]
    assert out['words'][0]['end'] == 0.3
    assert out['words'][2]['end'] == 1.8           # normal words untouched


def test_assign_speakers_judges_clamped_but_keeps_aligned_timings():
    seg = _seg([('долларов', 0.0, 0.4, None), ('наверное.', 0.9, 5.3, None)])
    seen = {}

    class FakeDiarizer:
        def assign(self, result, segments):
            seen['end'] = segments[0]['end']
            out = []
            for s in segments:
                s = dict(s, speaker='G')
                s['words'] = [dict(w, speaker='G') for w in s['words']]
                out.append(s)
            return out

    out = assign_speakers(FakeDiarizer(), object(), [seg])
    assert seen['end'] == 0.9 + 1.2
    assert out[0]['end'] == 5.3 and out[0]['words'][1]['end'] == 5.3
    assert out[0]['speaker'] == 'G'
    assert [w['speaker'] for w in out[0]['words']] == ['G', 'G']
