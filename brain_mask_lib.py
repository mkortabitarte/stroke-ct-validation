import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HEAD_THRESHOLD = 30
ITER_CLOSE = 3
MIN_PX_REGION = 500
MIN_FRAC_INTERIOR = 0.15

def load_img_256(path):
    img = Image.open(path).convert("L")
    return np.array(img.resize((256, 256), Image.BILINEAR))

def major_region(mask):
    labels, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, labels, range(1, n + 1))
    return labels == (np.argmax(sizes) + 1)

def big_regions(mask, min_px=MIN_PX_REGION):
    labels, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, labels, range(1, n + 1))
    bigs = [i + 1 for i, t in enumerate(sizes) if t >= min_px]
    return np.isin(labels, bigs)

def brain_mask(img, bone_threshold=250, soften=False):
    """Validated configuration (Protocol Part 2): 250, no smoothing."""
    if soften:
        img = ndi.gaussian_filter(img.astype(float), sigma=1)
    head = major_region(ndi.binary_fill_holes(img > HEAD_THRESHOLD))
    bone = (img >= bone_threshold) & head
    for it in [ITER_CLOSE, 6, 9, 12]:
        pad = it + 2
        bone_c = np.pad(bone, pad)
        bone_c = ndi.binary_closing(bone_c, structure=np.ones((3, 3)), iterations=it)
        bone_c = bone_c[pad:-pad, pad:-pad]
        interior = ndi.binary_fill_holes(bone_c) & ~bone_c
        if interior.sum() >= MIN_FRAC_INTERIOR * head.sum():
            break
    brain = interior & (img > HEAD_THRESHOLD) & (img < bone_threshold)
    brain = ndi.binary_opening(brain, iterations=2)
    if not brain.any():
        return brain
    brain = big_regions(brain)
    return ndi.binary_fill_holes(brain)
