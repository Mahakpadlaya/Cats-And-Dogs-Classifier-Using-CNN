from PIL import Image
import os

dataset_dir = "train"

for root, dirs, files in os.walk(dataset_dir):
    for file in files:

        path = os.path.join(root, file)

        try:
            img = Image.open(path)
            img.verify()

        except:
            print("Deleting corrupted image:", path)
            os.remove(path)
