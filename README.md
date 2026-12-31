# Practical AI and Machine Learning Projects in Python

Six Jupyter projects by **Muhammad Anis Nawab**, developed while completing the Packt course on Coursera.

| Project | Approach | Code |
| --- | --- | --- |
| [Car price prediction](01-car-prices/) | Linear regression | [Notebook](01-car-prices/project.ipynb) |
| [Customer segmentation](02-customer-segments/) | K-means | [Notebook](02-customer-segments/project.ipynb) |
| [Lung cancer survey classification](03-lung-survey/) | Random forests | [Notebook](03-lung-survey/project.ipynb) |
| [Fruit image classification](04-fruit-cnn/) | TensorFlow and Keras | [Notebook](04-fruit-cnn/project.ipynb) |
| [Movie review sentiment](05-review-sentiment/) | TF-IDF and DistilBERT | [Notebook](05-review-sentiment/project.ipynb) |
| [YOLO image and video detection](06-yolo-traffic/) | YOLOv8 and OpenCV | [Notebook](06-yolo-traffic/project.ipynb) |

## Run one project

Use Python 3.11 and a separate environment for each project. For example, from the repository root on Windows PowerShell run

```powershell
cd 01-car-prices
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

On macOS or Linux use `.venv/bin/python` instead. Open `project.ipynb` in its project folder and run the cells in order. See each project’s README for file names, expected columns and additional setup.

## Data and reproducibility

Supply your own authorized inputs in each local `data/` directory. The public source package excludes datasets, recordings, weights and saved notebook outputs. Some examples download pretrained models. Clear notebook outputs before sharing changes to avoid exposing private data.

These are learning experiments. Scores describe a particular dataset and split. They do not establish performance on new populations or production data.
