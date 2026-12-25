
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("coins.jpg")

if img is None:
    raise FileNotFoundError("Не знайдено coins.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(
    gray,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    kernel,
    iterations=2
)

sure_bg = cv2.dilate(
    opening,
    kernel,
    iterations=3
)

dist_transform = cv2.distanceTransform(
    opening,
    cv2.DIST_L2,
    5
)

_, sure_fg = cv2.threshold(
    dist_transform,
    0.7 * dist_transform.max(),
    255,
    0
)

sure_fg = np.uint8(sure_fg)

unknown = cv2.subtract(sure_bg, sure_fg)

_, markers = cv2.connectedComponents(sure_fg)

markers = markers + 1
markers[unknown == 255] = 0

result = img.copy()

markers = cv2.watershed(result, markers)

result[markers == -1] = [255, 0, 0]

titles = [
    "Original image",
    "Binary threshold",
    "Opening",
    "Sure background",
    "Sure foreground",
    "Watershed result"
]

images = [
    cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
    thresh,
    opening,
    sure_bg,
    sure_fg,
    cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
]

fig, axes = plt.subplots(2, 3, figsize=(14, 9))

for ax, title, image in zip(axes.ravel(), titles, images):
    if len(image.shape) == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

plt.savefig("task6_results.png", dpi=150)

plt.show()

print("Сегментацію монет завершено!")
