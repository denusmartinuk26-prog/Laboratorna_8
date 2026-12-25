import cv2

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
faceCascade = cv2.CascadeClassifier(cascade_path)

if faceCascade.empty():
    raise RuntimeError("Не вдалося завантажити класифікатор!")

img = cv2.imread("messi_full.JPG")

if img is None:
    raise FileNotFoundError("Не знайдено messi_full.JPG!")

imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = faceCascade.detectMultiScale(
    imgGray,
    scaleFactor=1.1,
    minNeighbors=4,
    minSize=(30, 30)
)

print("Кількість знайдених облич:", len(faces))

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

cv2.imshow("Face Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()