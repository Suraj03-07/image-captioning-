import pickle
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from data_gen import DataGenerator
from model import build_model

# paths
captions_path = "data/captions_clean.pkl"
features_path = "data/features.pkl"
split_path = "data/split.pkl"
tokenizer_path = "data/tokenizer.pkl"
model_path = "data/best_model.keras"

# settings
batch_size = 32
epochs = 15

# load everything
captions = pickle.load(open(captions_path, "rb"))
features = pickle.load(open(features_path, "rb"))
split = pickle.load(open(split_path, "rb"))
tok_data = pickle.load(open(tokenizer_path, "rb"))

tokenizer = tok_data["tokenizer"]
vocab_size = tok_data["vocab_size"]

# data generators
train_gen = DataGenerator(split["train"], captions, features, tokenizer, vocab_size, batch_size)
val_gen = DataGenerator(split["val"], captions, features, tokenizer, vocab_size, batch_size)

print("Train batches:", len(train_gen))
print("Val batches:", len(val_gen))

# model
model = build_model(vocab_size)

# save the best model, stop early if no improvement
checkpoint = ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True, verbose=1)
early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

# train
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs,
    callbacks=[checkpoint, early_stop],
)

print("Training finished. Best model saved to", model_path)