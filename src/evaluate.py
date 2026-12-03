import pickle
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from predict import generate_caption

captions = pickle.load(open("data/captions_clean.pkl", "rb"))
split = pickle.load(open("data/split.pkl", "rb"))

# use 500 test images first (the full 3179 is slow on a laptop)
test_images = split["test"]
print("Images:", len(test_images))

actual = []
predicted = []

for i, name in enumerate(test_images):
    pred = generate_caption(name).split()[:500]

    refs = []
    for cap in captions[name]:
        words = cap.replace("startseq", "").replace("endseq", "").split()
        refs.append(words)

    actual.append(refs)
    predicted.append(pred)

    if (i + 1) % 100 == 0:
        print("done", i + 1)

smooth = SmoothingFunction().method1

print("BLEU-1:", corpus_bleu(actual, predicted, weights=(1, 0, 0, 0), smoothing_function=smooth))
print("BLEU-2:", corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth))
print("BLEU-3:", corpus_bleu(actual, predicted, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth))
print("BLEU-4:", corpus_bleu(actual, predicted, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))