import cv2

img = cv2.imread("messi_full.JPG")

if img is None:
    print("Помилка завантаження зображення!")
else:
    cv2.imshow("Messi Image", img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()