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


def split_patients(records, val_fraction=0.15, test_fraction=0.15, seed=42):
    """
    records: a list of (path, class name, patient ID).
    Returns a dictionary: patient ID -> "train", "val" or "test".
    """
    # count the slices of every patient, separately for each class
    slices = defaultdict(lambda: defaultdict(int))
    for _, class_name, patient_id in records:
        slices[class_name][patient_id] += 1

    # splitting class by class keeps the class balance similar in every split
    rng = random.Random(seed)
    split_of = {}
    for class_name in sorted(slices):
        counts = slices[class_name]
        patients = sorted(counts)  # sorted first, so the seed gives the same result
        rng.shuffle(patients)

        total = sum(counts.values())
        done = 0
        for patient_id in patients:
            if patient_id in split_of:
                raise ValueError(f"patient {patient_id} appears in two classes")

            # fill test first, then val, and everything left goes to train
            if done < test_fraction * total:
                split_of[patient_id] = "test"
            elif done < (test_fraction + val_fraction) * total:
                split_of[patient_id] = "val"
            else:
                split_of[patient_id] = "train"
            done += counts[patient_id]

    return split_of
