# %%
 


# %%
from ultralytics import YOLO

# %%
model = YOLO("yolov8x.pt")

# %%
result = model("download.jpg")
result

# %%
result[0].show()

# %%
import matplotlib.pyplot as plt

result = model("human.jpeg")

plt.figure(figsize=(10, 8))
plt.imshow(result[0].plot()[:, :, ::-1])
plt.axis("off")
plt.show()

# %%
video_file = "dhaka_traffic"

# %%
# %pip install opencv-python

# %%
import cv2

video_file = "dhaka_traffic.mp4"

cap = cv2.VideoCapture(video_file)

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        break

    results = model(frame, verbose=False)

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Traffic Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# %%

