
from pathlib import Path

dataset = Path("../training_data")
MAX_LENGTH = 25

for split in ["train", "val"]:

    source = dataset / f"{split}_list.txt"
    output = dataset / f"{split}_list_filtered.txt"
    excluded = dataset / f"{split}_list_long.txt"

    accepted = []
    rejected = []

    for line in source.read_text(encoding="utf-8").splitlines():

        if "\t" not in line:
            continue

        image_path, text = line.split("\t", 1)

        if 0 < len(text) <= MAX_LENGTH:
            accepted.append(line)
        else:
            rejected.append(line)

    output.write_text(
        "\n".join(accepted),
        encoding="utf-8"
    )

    excluded.write_text(
        "\n".join(rejected),
        encoding="utf-8"
    )

    print(f"\n{split.upper()}")
    print("Accepted:", len(accepted))
    print("Excluded:", len(rejected))
    print("Saved:", output)

print("\nLABEL PREPARATION COMPLETE")
