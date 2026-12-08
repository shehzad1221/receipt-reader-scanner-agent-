
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

DATASET = Path("training_data")
LABEL_FILE = DATASET / "train_list.txt"

lines = LABEL_FILE.read_text(
    encoding="utf-8"
).splitlines()

for line in lines[:15]:

    image_path, label = line.split("\t", 1)

    image = cv2.imread(str(DATASET / image_path))

    if image is None:
        print(f"Cannot read: {image_path}")
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 3))
    plt.imshow(image)
    plt.title(f"Annotation: {label}")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
