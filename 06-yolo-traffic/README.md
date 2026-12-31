# YOLO image and video detection

Inspect boxes and scores on still images and preview detections in a traffic video. The preview stops after 120 frames. Change the video path or confidence threshold to compare runs.

[Open notebook](project.ipynb) · [Setup](../README.md)

## Local inputs

Place these files in this project’s `data/` folder.

- `download.jpg`
- `human.jpeg`
- `dhaka_traffic.mp4`
- `british_highway_traffic.mp4`

The default is YOLOv8 Nano for CPU use. Weights download on first use. Switch to yolov8x.pt to match the original experiment. British highway footage is an optional alternative. Interrupt the kernel to stop early.
