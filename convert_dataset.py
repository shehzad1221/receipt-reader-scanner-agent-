
import argparse
import json
import random
from pathlib import Path

import cv2


def find_image(root, image_name):
    path = root / image_name

    if path.exists():
        return path

    # Some PPOCRLabel exports store only a filename.
    matches = list(root.rglob(Path(image_name).name))

    return matches[0] if matches else None


def crop_region(image, points):
    points = [[float(x), float(y)] for x, y in points]

    # Axis-aligned crop. Suitable for an initial dataset conversion.
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    x1 = max(0, int(min(xs)))
    y1 = max(0, int(min(ys)))
    x2 = min(image.shape[1], int(max(xs)))
    y2 = min(image.shape[0], int(max(ys)))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--label", default="dataset/Label.txt")
    parser.add_argument("--images", default="dataset/images")
    parser.add_argument("--output", default="training_data")
    parser.add_argument("--val-ratio", type=float, default=0.20)

    args = parser.parse_args()

    label_file = Path(args.label)
    image_root = Path(args.images)
    output_root = Path(args.output)

    if not label_file.exists():
        raise FileNotFoundError(label_file)

    # Each record belongs to its original document.
    documents = []

    with label_file.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):

            line = line.rstrip("\n")

            if not line.strip():
                continue

            parts = line.split("\t", 1)

            if len(parts) != 2:
                print(f"Skipping invalid line {line_number}")
                continue

            image_name, annotation_json = parts

            try:
                annotations = json.loads(annotation_json)
            except json.JSONDecodeError:
                print(f"Invalid JSON on line {line_number}")
                continue

            image_path = find_image(image_root, image_name)

            if image_path is None:
                print(f"Image not found: {image_name}")
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Could not read: {image_path}")
                continue

            crops = []

            for index, annotation in enumerate(annotations):

                text = annotation.get("transcription", "").strip()
                points = annotation.get("points", [])

                # Ignore empty or intentionally unreadable annotations.
                if not text or text == "###" or len(points) < 4:
                    continue

                crop = crop_region(image, points)

                if crop is None:
                    continue

                crops.append((index, crop, text))

            if crops:
                documents.append({
                    "name": image_path.name,
                    "crops": crops
                })

    if len(documents) < 2:
        raise ValueError(
            "At least two source documents are required "
            "to create separate training and validation sets."
        )

    random.seed(42)
    random.shuffle(documents)

    val_count = max(1, round(len(documents) * args.val_ratio))
    val_documents = documents[:val_count]
    train_documents = documents[val_count:]

    if not train_documents:
        raise ValueError("No training documents remain.")

    train_dir = output_root / "train"
    val_dir = output_root / "val"

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    train_labels = []
    val_labels = []

    def save_documents(selected, folder, labels, prefix):

        for document_number, document in enumerate(selected):

            for index, crop, text in document["crops"]:

                filename = (
                    f"{prefix}_{document_number:04d}_{index:04d}.jpg"
                )

                image_path = folder / filename

                success = cv2.imwrite(str(image_path), crop)

                if not success:
                    print(f"Failed to save {image_path}")
                    continue

                relative_path = f"{folder.name}/{filename}"

                labels.append(f"{relative_path}\t{text}")

    save_documents(
        train_documents, train_dir, train_labels, "train"
    )

    save_documents(
        val_documents, val_dir, val_labels, "val"
    )

    (output_root / "train_list.txt").write_text(
        "\n".join(train_labels),
        encoding="utf-8"
    )

    (output_root / "val_list.txt").write_text(
        "\n".join(val_labels),
        encoding="utf-8"
    )

    print("\nDATASET CONVERSION COMPLETE")
    print("Training documents:", len(train_documents))
    print("Validation documents:", len(val_documents))
    print("Training text crops:", len(train_labels))
    print("Validation text crops:", len(val_labels))
    print("Output folder:", output_root.resolve())


if __name__ == "__main__":
    main()
