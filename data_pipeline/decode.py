"""
decode.py
~~~~~~~~~

Reads the .mat files of the brain tumor dataset (Jun Cheng, Figshare).

The files are saved in the MATLAB v7.3 format, which is really HDF5, so they
need h5py (scipy.io.loadmat cannot open them). Every file is one MRI slice
stored in a struct called "cjdata":

    image        512x512 int16, grayscale, a different value range in each file
    label        1 = meningioma, 2 = glioma, 3 = pituitary tumor
    PID          patient ID, stored as character codes
    tumorBorder  outline of the tumor (not used here)
    tumorMask    mask of the tumor (not used here)
"""

import h5py

# label in the file -> class name (also the folder name in dataset/)
LABEL_NAMES = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def read_info(path):
    """Return (class name, patient ID) without loading the image."""
    with h5py.File(path, "r") as file:
        label = int(file["cjdata/label"][0, 0])
        patient_id = "".join(chr(code) for code in file["cjdata/PID"][:, 0])

    if label not in LABEL_NAMES:
        raise ValueError(f"{path}: unknown label {label}")
    return LABEL_NAMES[label], patient_id


def read_image(path):
    """Return the MRI slice as a 2D array with its original values."""
    with h5py.File(path, "r") as file:
        image = file["cjdata/image"][()]

    # MATLAB stores arrays column by column, so h5py reads them on their side
    return image.T
