"""
preprocess.py
=============
Image transformations applied before an image enters the CNN.

Every model in this project uses THESE SAME transforms. Keeping them in one
file guarantees that the 3x3 and 5x5 models see identically prepared images.

Two kinds of transforms
-----------------------
* Training transforms: include random "augmentation" (random flips). This
  shows the network slightly different versions of the same cell each
  epoch, which helps it generalize instead of memorizing.
* Evaluation transforms: NO randomness. Validation and test images must be
  processed the same way every time so the results are repeatable.

About the values below
----------------------
ELPV images are 300 x 300 pixel grayscale (1 channel) images, according to
the dataset documentation (to be checked in dataset_preparation.ipynb).
We keep the native size so thin cracks are not blurred away by shrinking.
The normalization values are simple placeholders (map pixels to roughly
-1..1); they may be replaced by the real training-set mean and standard
deviation once the data has been inspected. Any change applies to BOTH
models.

RULE: training data only
------------------------
If normalization statistics (mean, standard deviation) are ever calculated
from the dataset, they must be calculated from the TRAINING split only,
never from validation or test images. Otherwise information about the test
images would "leak" into preprocessing and make results look better than
they really are. The same rule applies to any other value learned from
data (e.g. class weights).
"""

from __future__ import annotations

from torchvision import transforms

IMAGE_SIZE = 300  # pixels (height = width)
NUM_CHANNELS = 1  # grayscale electroluminescence images

# Placeholder normalization: (pixel - 0.5) / 0.5  ->  range about -1..1
NORMALIZE_MEAN = (0.593547,)
NORMALIZE_STD = (0.161286,)


def get_train_transforms() -> transforms.Compose:
    """Transforms for training images (with random augmentation)."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=NUM_CHANNELS),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            # A cell flipped left-right or upside-down is still the same
            # kind of cell, so flips do not change the correct label.
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),  # pixels 0..255 -> 0.0..1.0
            transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )


def get_eval_transforms() -> transforms.Compose:
    """Transforms for validation/test images (no randomness)."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=NUM_CHANNELS),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )
