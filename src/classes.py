"""Single source of truth for class labels, mappings, and display names."""

import re

CLASSES = [
    "erythrodermic",
    "guttate",
    "inverse",
    "nail",
    "plaque",
    "pustular",
]

PRETTY = {
    "erythrodermic": "Erythrodermic Psoriasis",
    "guttate": "Guttate Psoriasis",
    "inverse": "Inverse Psoriasis",
    "nail": "Nail Psoriasis",
    "plaque": "Plaque Psoriasis",
    "pustular": "Pustular Psoriasis",
}

LABEL_MAPPING = {
    "plaque psoriasis": "plaque",
    "guttate psoriasis": "guttate",
    "inverse psoriasis": "inverse",
    "nail psoriasis": "nail",
    "pustular psoriasis": "pustular",
    "erythrodermic psoriasis": "erythrodermic",
}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")

NUM_CLASSES = len(CLASSES)


def normalize_label(folder_name: str) -> str:
    s = folder_name.strip().lower()
    s = re.sub(r"\s+", " ", s)

    if s not in LABEL_MAPPING:
        raise ValueError(f"Unknown class folder: {folder_name}")

    return LABEL_MAPPING[s]


def classes_from_indices(class_indices: dict[str, int]) -> list[str]:
    """Return class names sorted by their integer index in the generator."""
    return sorted(class_indices.keys(), key=lambda k: class_indices[k])
