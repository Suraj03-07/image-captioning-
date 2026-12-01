from tensorflow.keras.layers import Input, Dense, Embedding, LSTM, Dropout, add
from tensorflow.keras.models import Model

max_len = 40


def build_model(vocab_size):
    # image branch
    img_input = Input(shape=(2048,))
    x1 = Dropout(0.4)(img_input)
    x1 = Dense(256, activation="relu")(x1)

    # text branch
    text_input = Input(shape=(max_len,))
    x2 = Embedding(vocab_size, 256, mask_zero=True)(text_input)
    x2 = Dropout(0.4)(x2)
    x2 = LSTM(256)(x2)

    # merge both
    merged = add([x1, x2])
    merged = Dense(256, activation="relu")(merged)
    output = Dense(vocab_size, activation="softmax")(merged)

    model = Model(inputs=[img_input, text_input], outputs=output)
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
    return model


if __name__ == "__main__":
    model = build_model(6921)
    model.summary()