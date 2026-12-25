
import cv2

img = cv2.imread("messi_full.JPG")

if img is None:
    print("Помилка завантаження зображення!")
    exit()

print("Розмір початкового зображення:", img.shape)

imgResize = cv2.resize(img, (1000, 500))

print("Розмір зміненого зображення:", imgResize.shape)

imgCropped = img[60:140, 205:270]

cv2.imshow("Original Image", img)

cv2.imshow("Cropped Face", imgCropped)

cv2.waitKey(0)

cv2.destroyAllWindows()
