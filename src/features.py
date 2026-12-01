import pickle
import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tqdm import tqdm

# paths (change image_dir if your folder is different)
image_dir = "data/flickr30k_images/"
captions_path = "data/captions_clean.pkl"
features_path = "data/features.pkl"

limit = None

# get the list of image names
captions = pickle.load(open(captions_path, "rb"))
image_names = list(captions.keys())
if limit is not None:
    image_names = image_names[:limit]
print("Images to process:", len(image_names))

# load InceptionV3 without the last classification layer
# pooling="avg" gives us one vector of 2048 numbers per image
model = InceptionV3(weights="imagenet", include_top=False, pooling="avg")


# read one image file and get it ready for the model
def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (299, 299))
    img = preprocess_input(img)
    return img


# build a pipeline that loads images in batches
paths = [image_dir + name for name in image_names]
dataset = tf.data.Dataset.from_tensor_slices(paths)
dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.batch(64)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# run every batch through the CNN and store the result
features = {}
i = 0
for batch in tqdm(dataset):
    output = model.predict(batch, verbose=0)
    for vector in output:
        features[image_names[i]] = vector
        i += 1

print("Features extracted:", len(features))
print("Shape of one feature:", features[image_names[0]].shape)

pickle.dump(features, open(features_path, "wb"))
print("Saved to", features_path)