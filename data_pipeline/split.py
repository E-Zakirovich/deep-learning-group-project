"""
split.py
~~~~~~~~

Splits the slices into train / val / test by PATIENT, not by image.

One patient has many slices that look almost the same. If some of them were in
train and others in test, the model could recognise the patient instead of the
tumor, and the test accuracy would look better than it really is.
"""

import random
from collections import defaultdict
from string import ascii_uppercase


def base_id(patient_id):
    """
    "MR051644C" -> "MR051644"

    Some IDs differ only in the last letter. They are probably scans of the
    same person on different dates, so they are kept together to be safe.
    """
    return patient_id.rstrip(ascii_uppercase)


def split_patients(records, val_fraction=0.15, test_fraction=0.15, seed=42):
    """
    records: a list of (path, class name, patient ID).
    Returns a dictionary: patient ID -> "train", "val" or "test".
    """
    # count the slices of every person, separately for each class
    slices = defaultdict(lambda: defaultdict(int))
    for _, class_name, patient_id in records:
        slices[class_name][base_id(patient_id)] += 1

    # splitting class by class keeps the class balance similar in every split
    rng = random.Random(seed)
    split_of = {}
    for class_name in sorted(slices):
        counts = slices[class_name]
        people = sorted(counts)  # sorted first, so the seed gives the same result
        rng.shuffle(people)

        total = sum(counts.values())
        done = 0
        for person in people:
            if person in split_of:
                raise ValueError(f"patient {person} appears in two classes")

            # fill test first, then val, and everything left goes to train
            if done < test_fraction * total:
                split_of[person] = "test"
            elif done < (test_fraction + val_fraction) * total:
                split_of[person] = "val"
            else:
                split_of[person] = "train"
            done += counts[person]

    return {patient_id: split_of[base_id(patient_id)] for _, _, patient_id in records}
