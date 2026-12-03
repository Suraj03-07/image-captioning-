import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from predict import model, features, tokenizer, index_to_word, max_len


def beam_search_caption(image_name, beam_width=3):
    feature = features[image_name].reshape(1, 2048)
    start_id = tokenizer.word_index["startseq"]
    end_id = tokenizer.word_index["endseq"]

    # each beam is (list of word ids, total log probability)
    beams = [([start_id], 0.0)]

    for _ in range(max_len):
        new_beams = []
        for seq, score in beams:
            # a finished caption stays as it is
            if seq[-1] == end_id:
                new_beams.append((seq, score))
                continue

            padded = pad_sequences([seq], maxlen=max_len, padding="post")
            probs = model([feature, padded], training=False).numpy()[0]

            # take the top few next words
            top_ids = np.argsort(probs)[-beam_width:]
            for word_id in top_ids:
                new_seq = seq + [int(word_id)]
                new_score = score + np.log(probs[word_id] + 1e-10)
                new_beams.append((new_seq, new_score))

        # keep only the best beams
        new_beams.sort(key=lambda b: b[1], reverse=True)
        beams = new_beams[:beam_width]

        # stop if every beam is finished
        if all(b[0][-1] == end_id for b in beams):
            break

    words = []
    for word_id in beams[0][0]:
        word = index_to_word.get(word_id)
        if word is None or word in ("startseq", "endseq"):
            continue
        words.append(word)
    return " ".join(words)