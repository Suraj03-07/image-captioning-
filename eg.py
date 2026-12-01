import pickle
import matplotlib.pyplot as plt
from PIL import Image

captions = pickle.load(open("data/captions_clean.pkl", "rb"))
img_name = list(captions.keys())[5]

img = Image.open("data/flickr30k_images/" + img_name)
plt.imshow(img)
plt.axis("off")
plt.title(captions[img_name][0], fontsize=8)
plt.show()