
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Завантаження зображення монет
img = cv2.imread("coins_2.JPG")

if img is None:
    raise FileNotFoundError("Не знайдено coins_2.JPG")

# Підготовка зображення
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Бінаризація
_, binary = cv2.threshold(
    blur,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# Видалення дрібного шуму
kernel = np.ones((3, 3), np.uint8)

binary = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    kernel,
    iterations=1
)

# Пошук контурів монет
contours, _ = cv2.findContours(
    binary,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

coins = []
features = []

image_area = img.shape[0] * img.shape[1]

for contour in contours:

    area = cv2.contourArea(contour)

    # Відкидання дуже маленьких контурів
    if area < image_area * 0.0005:
        continue

    x, y, w, h = cv2.boundingRect(contour)

    if w < 10 or h < 10:
        continue

    # Створення маски монети
    mask = np.zeros((h, w), dtype=np.uint8)

    shifted = contour - [x, y]

    cv2.drawContours(
        mask,
        [shifted],
        -1,
        255,
        -1
    )

    roi = img[y:y+h, x:x+w]

    # Отримання кольорових ознак
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    mean_hsv = cv2.mean(hsv, mask=mask)[:3]

    # Формування ознак для кластеризації
    relative_size = area / image_area

    features.append([
        relative_size,
        mean_hsv[0] / 180.0,
        mean_hsv[1] / 255.0,
        mean_hsv[2] / 255.0,
        w / max(h, 1)
    ])

    coins.append((x, y, w, h, contour))

# Перевірка знайдених монет
if len(coins) < 2:
    raise RuntimeError(
        "Знайдено недостатньо монет. "
        "Перевірте зображення або параметри бінаризації."
    )

# Підготовка даних
X = np.asarray(features, dtype=np.float32)

# Автоматичний вибір кількості груп
best_model = None
best_score = -1

maximum_k = min(6, len(coins) - 1)

for k in range(2, maximum_k + 1):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    if len(set(labels)) > 1:

        score = silhouette_score(X, labels)

        if score > best_score:
            best_score = score
            best_model = model

labels = best_model.labels_

# Кольори для різних груп
palette = [
    (0, 0, 255),
    (0, 180, 0),
    (255, 0, 0),
    (0, 220, 220),
    (220, 0, 220),
    (255, 140, 0)
]

result = img.copy()

# Виділення монет різними кольорами
for coin, label in zip(coins, labels):

    x, y, w, h, contour = coin

    color = palette[int(label) % len(palette)]

    cv2.drawContours(
        result,
        [contour],
        -1,
        color,
        3
    )

    cv2.putText(
        result,
        "Group " + str(int(label) + 1),
        (x, max(20, y - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

# Відображення початкового та обробленого зображень
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("Original image")
axes[0].axis("off")

axes[1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
axes[1].set_title("Segmented coins")
axes[1].axis("off")

plt.tight_layout()

# Збереження результату
plt.savefig("task7_results.png", dpi=150)

plt.show()

print("Кількість знайдених монет:", len(coins))
print("Кількість груп:", len(set(labels)))
print("Оцінка кластеризації:", round(best_score, 3))
print("Результат збережено у task7_results.png")
