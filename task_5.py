
import cv2
import matplotlib.pyplot as plt

img = cv2.imread("messi_full.JPG", cv2.IMREAD_GRAYSCALE)
template = cv2.imread("messi_face.JPG", cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Не знайдено messi_full.JPG")

if template is None:
    raise FileNotFoundError("Не знайдено messi_face.JPG")

h, w = template.shape

methods = [
    ("TM_CCOEFF", cv2.TM_CCOEFF),
    ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED),
    ("TM_CCORR", cv2.TM_CCORR),
    ("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED),
    ("TM_SQDIFF", cv2.TM_SQDIFF),
    ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED)
]

fig, axes = plt.subplots(6, 2, figsize=(12, 24))

for i, (name, method) in enumerate(methods):

    result = cv2.matchTemplate(img, template, method)

    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

    if method in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        top_left = min_loc
    else:
        top_left = max_loc

    bottom_right = (
        top_left[0] + w,
        top_left[1] + h
    )

    detected = cv2.cvtColor(img.copy(), cv2.COLOR_GRAY2RGB)

    cv2.rectangle(
        detected,
        top_left,
        bottom_right,
        (255, 0, 0),
        3
    )

    axes[i, 0].imshow(result, cmap="gray")
    axes[i, 0].set_title(name + " - результат")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(detected)
    axes[i, 1].set_title(name + " - знайдена область")
    axes[i, 1].axis("off")

    print(name, "Координати:", top_left)

plt.tight_layout()


plt.savefig("task5_results.png", dpi=150)

plt.show()
