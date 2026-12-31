# Practical AI and Machine Learning Projects in Python

Six original Jupyter projects by **Muhammad Anis Nawab** from the Packt course on Coursera.

Choose **Python** to read the code directly or **Notebook** to see the original cells, saved results and plots.

| Project | Source | Jupyter |
| --- | --- | --- |
| [Car price prediction](01-car-prices/) | [Python](01-car-prices/Car_Price_Prediction.py) | [Notebook](01-car-prices/Car_Price_Prediction.ipynb) |
| [Customer segmentation](02-customer-segments/) | [Python](02-customer-segments/Customer_segmentation.py) | [Notebook](02-customer-segments/Customer_segmentation.ipynb) |
| [Lung cancer survey classification](03-lung-survey/) | [Python](03-lung-survey/Lungs_Cancer_Classification.py) | [Notebook](03-lung-survey/Lungs_Cancer_Classification.ipynb) |
| [Fruit image classification](04-fruit-cnn/) | [Python](04-fruit-cnn/Image_Classification.py) | [Notebook](04-fruit-cnn/Image_Classification.ipynb) |
| [Movie review sentiment](05-review-sentiment/) | [Python](05-review-sentiment/NLP.py) | [Notebook](05-review-sentiment/NLP.ipynb) |
| [YOLO image and video detection](06-yolo-traffic/) | [Python](06-yolo-traffic/Image_object_detection_using_yolo.py) | [Notebook](06-yolo-traffic/Image_object_detection_using_yolo.ipynb) |

## Run locally

Use Python 3.11 and a separate virtual environment for each project. For example, in Windows PowerShell from the repository root run

```powershell
cd 01-car-prices
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

On Linux or macOS use `.venv/bin/python`. Place the authorized inputs listed in each project README beside its notebook. Select the corresponding kernel and run cells in order.

## About the files

Notebook source cells are unchanged. Selected customer and survey rows, local paths and transient progress widgets are omitted from published outputs. Python exports use cell markers and comment out notebook-only installation commands. The scripts are for reading or running in an editor. Jupyter displays expression results automatically.

Datasets, input media and model weights are excluded. Some examples download models on first use. Results are from the original experiments. See the project notes for limitations.
