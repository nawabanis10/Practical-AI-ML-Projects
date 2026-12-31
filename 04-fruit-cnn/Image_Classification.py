# %%
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers,models

print(tf.__version__)

# %%
import zipfile

with zipfile.ZipFile("image classification data.zip", "r") as zip_ref:
    zip_ref.extractall("dataset")

print("Dataset extracted successfully!")

# %%
DATA_DIR_TRAINING = "dataset/train"
DATA_DIR_VALIDATION = "dataset/valid"
DATA_DIR_TESTING = "dataset/test"

img_size = (224, 224)
batch_size = 32

# %%
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_TRAINING,
    seed=42,
    image_size=img_size,
    batch_size=batch_size
)

train_ds

# %%
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_VALIDATION,
    seed=42,
    image_size=img_size,
    batch_size=batch_size
)

val_ds

# %%
class_names = train_ds.class_names
num_classes = len(class_names)
class_names

# %%
model = models.Sequential([
    layers.Rescaling(1./255, input_shape = img_size + (3,)),
    layers.Conv2D(16, 3, activation = "relu"),
    layers.MaxPool2D(),
    layers.Conv2D(32, 3, activation = "relu"),
    layers.MaxPool2D(),
    layers.Conv2D(64, 3, activation = "relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation = "relu"),
    layers.Dropout(0.5),
    layers.Dense(num_classes,activation = "softmax"),
])



# %%
model.compile(
    optimizer = "adam",
    loss = "sparse_categorical_crossentropy",
    metrics = ["accuracy"])

# %%
history= model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5)

# %%
import numpy as np

def predict_image(img_path):
    img = tf.keras.utils.load_img(img_path, target_size=img_size)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    class_id = np.argmax(score)
    class_name = class_names[class_id]
    confidence = 100 * np.max(score)

    return class_name, confidence


class_name, confidence = predict_image("Apple (1).jpeg")

print(f"Predicted: {class_name} ({confidence:.2f}% confidence)")

# %%

