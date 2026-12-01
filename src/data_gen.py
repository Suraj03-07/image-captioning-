import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import Sequence

# max length cap (instead of 80)
max_len = 40


class DataGenerator(Sequence):
    # gives the model one batch of examples at a time
    def __init__(self, image_names, captions, features, tokenizer, vocab_size, batch_size=64):
        self.image_names = image_names
        self.captions = captions
        self.features = features
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.batch_size = batch_size

    def __len__(self):
        # number of batches per epoch (one batch = batch_size images)
        return int(np.ceil(len(self.image_names) / self.batch_size))

    def __getitem__(self, index):
        start = index * self.batch_size
        end = start + self.batch_size
        batch_images = self.image_names[start:end]

        X1 = []   # image vectors
        X2 = []   # words so far
        y = []    # next word

        for name in batch_images:
            feature = self.features[name]
            for cap in self.captions[name]:
                seq = self.tokenizer.texts_to_sequences([cap])[0]
                if len(seq) > max_len:
                    continue        # skip very long captions

                # make one example for each word position
                for i in range(1, len(seq)):
                    in_seq = seq[:i]
                    out_word = seq[i]
                    in_seq = pad_sequences([in_seq], maxlen=max_len, padding="post")[0]

                    X1.append(feature)
                    X2.append(in_seq)
                    y.append(out_word)

        return (np.array(X1), np.array(X2)), np.array(y)

    def on_epoch_end(self):
        # shuffle images so every epoch has a different order
        np.random.shuffle(self.image_names)


# quick test: run this file directly to check the generator
if __name__ == "__main__":
    captions = pickle.load(open("data/captions_clean.pkl", "rb"))
    features = pickle.load(open("data/features.pkl", "rb"))
    split = pickle.load(open("data/split.pkl", "rb"))
    tok_data = pickle.load(open("data/tokenizer.pkl", "rb"))

    tokenizer = tok_data["tokenizer"]
    vocab_size = tok_data["vocab_size"]

    gen = DataGenerator(split["train"], captions, features, tokenizer, vocab_size, batch_size=2)
    print("Batches per epoch:", len(gen))

    (X1, X2), y = gen[0]
    print("X1 (image vectors):", X1.shape)
    print("X2 (word sequences):", X2.shape)
    print("y (next words):", y.shape)
    print("First input sequence:", X2[0])
    print("Its answer:", y[0])