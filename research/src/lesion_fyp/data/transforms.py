"""Image transforms. One versioned set for training, one for evaluation.

Rules:
- All images are resized to 224 x 224.
- Evaluation uses a fixed, deterministic transform. No random augmentation.
- Training augmentation happens AFTER the split, so an augmented copy can
  never leak into another split.
- Masks are resized with nearest-neighbour only, so binary values stay binary.
- Masks are never used as a model input. They are used only for IoU in Milestone 3.
"""
from PIL import Image

IMAGE_SIZE = 224
# ImageNet mean and std, used by timm pretrained weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resize_image_pil(image, size=IMAGE_SIZE):
    """Resize a PIL image to size x size, with bilinear interpolation."""
    return image.resize((size, size), Image.BILINEAR)


def resize_mask_pil(mask, size=IMAGE_SIZE):
    """Resize a PIL mask to size x size, with nearest-neighbour interpolation.

    Nearest-neighbour keeps the mask binary. Bilinear would create grey values.
    """
    return mask.resize((size, size), Image.NEAREST)


def get_train_transforms(size=IMAGE_SIZE):
    """Training transforms: resize, random rotation, flips, colour jitter.

    Rotation is plus or minus 20 degrees, as set in the proposal. Flips are
    horizontal and vertical. Colour jitter covers brightness, contrast,
    and saturation. These settings help accuracy by showing the model the
    same lesion from more angles and lightings. See docs/MILESTONE-2.md.

    Returns a torchvision transform. Requires torchvision at call time, not at import.
    """
    import torchvision.transforms as T

    return T.Compose(
        [
            T.Resize((size, size)),
            T.RandomRotation(degrees=20),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(size=IMAGE_SIZE):
    """Evaluation transforms: fixed resize only, then tensor and normalise."""
    import torchvision.transforms as T

    return T.Compose(
        [
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
