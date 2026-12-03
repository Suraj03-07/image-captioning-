import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

max_len = 40

# load everything
model = load_model("data/best_model.keras")
features = pickle.load(open("data/features.pkl", "rb"))
tok_data = pickle.load(open("data/tokenizer.pkl", "rb"))
tokenizer = tok_data["tokenizer"]

# word id -> word
index_to_word = {}
for word, index in tokenizer.word_index.items():
    index_to_word[index] = word


def generate_caption(image_name):
    feature = features[image_name].reshape(1, 2048)
    text = "startseq"

    for _ in range(max_len):
        seq = tokenizer.texts_to_sequences([text])[0]
        seq = pad_sequences([seq], maxlen=max_len, padding="post")

        probs = model([feature, seq], training=False).numpy()
        next_id = int(np.argmax(probs))
        word = index_to_word.get(next_id)

        if word is None or word == "endseq":
            break
        text += " " + word

    return text.replace("startseq", "").strip()


if __name__ == "__main__":
    split = pickle.load(open("data/split.pkl", "rb"))
    captions = pickle.load(open("data/captions_clean.pkl", "rb"))

    # try 5 test images
    for name in split["test"][:5]:
        print("Image:", name)
        print("Predicted:", generate_caption(name))
        print("Real:     ", captions[name][0].replace("startseq", "").replace("endseq", "").strip())
        print()