# AI-Powered Industrial Quality Inspection System
# ================================================

# Import Required Libraries

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load Dataset CSV
df = pd.read_csv("dataset/1cls.csv")

# Explore Dataset
print(df.head())
print("Dataset Shape:", df.shape)
print(df.info())
print(df.describe())

# Total product categories

print("Total Products:", df["object"].nunique())

print("Product Categories:")
print(df["object"].unique())

# Check Normal and Anomalous Images

print("Image Labels:")
print(df["label"].value_counts())

# 7. Check Image File Availability

print("Checking Image Availability:")

for folder in ["data/raw", "dataset", "."]:
    image_path = os.path.join(folder, df["image"].iloc[0])
    print(folder, ":", os.path.exists(image_path))


# Check Image Availability for All Products

products = df["object"].unique()

for product in products:

    image_path = os.path.join(
        "data/raw",
        df[df["object"] == product]["image"].iloc[0]
    )

    print(product, ":", os.path.exists(image_path))
    
# Display One Available Sample Image from Each Product

products = df["object"].unique()

plt.figure(figsize=(15, 10))

for i, product in enumerate(products):

    product_data = df[df["object"] == product]

    # Find the first available image
    image_path = None

    for _, row in product_data.iterrows():

        path = os.path.join("data/raw", row["image"])

        if os.path.exists(path):
            image_path = path
            break

    # Display image
    if image_path is not None:

        img = plt.imread(image_path)

        plt.subplot(3, 4, i + 1)
        plt.imshow(img)
        plt.title(product.capitalize())
        plt.axis("off")

    else:
        print("No available image:", product)

plt.tight_layout()
plt.show()

# Display Normal and Anomaly Images

plt.figure(figsize=(10, 5))

# Select 2 Normal Images
normal_images = df[df["label"] == "normal"].head(2)

# Select 2 Anomaly Images
anomaly_images = df[df["label"] == "anomaly"].head(2)

sample_images = pd.concat([normal_images, anomaly_images])

for i, row in enumerate(sample_images.itertuples()):

    image_path = os.path.join("data/raw", row.image)

    img = plt.imread(image_path)

    plt.subplot(1, 4, i + 1)
    plt.imshow(img)
    plt.title(row.label.capitalize())
    plt.axis("off")

plt.tight_layout()
plt.show()

# Select All Product Categories

product_df = df.copy()

print("Total Product Categories:", product_df["object"].nunique())

print("\nProduct Categories:")
print(product_df["object"].unique())

# Check Normal and Anomaly Images

print("\nImage Labels:")
print(product_df["label"].value_counts())

# Image Preprocessing



import cv2

IMAGE_SIZE = 128

images = []
labels = []
splits = []

for row in product_df.itertuples():

    image_path = os.path.join("data/raw", row.image)

    img = cv2.imread(image_path)

    if img is None:
        continue

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    images.append(img)
    labels.append(0 if row.label == "normal" else 1)
    splits.append(row.split)

X = np.array(images, dtype="float32") / 255.0
y = np.array(labels)
splits = np.array(splits)

print("Image Data Shape:", X.shape)
print("Label Data Shape:", y.shape)

# Split Dataset into Training and Testing

X_train = X[splits == "train"]
y_train = y[splits == "train"]

X_test = X[splits == "test"]
y_test = y[splits == "test"]

print("Training Images:", X_train.shape[0])
print("Testing Images:", X_test.shape[0])

print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

# Calculate Class Weights

from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(class_weight="balanced",classes=np.unique(y_train),y=y_train)

class_weights = dict(enumerate(class_weights))

print("Class Weights:", class_weights)


# Build CNN Model

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

model = Sequential([

    # First Convolution Layer
    Conv2D(32, (3, 3), activation='relu',
           input_shape=(128, 128, 3)),

    MaxPooling2D((2, 2)),

    # Second Convolution Layer
    Conv2D(64, (3, 3), activation='relu'),

    MaxPooling2D((2, 2)),

    # Convert Feature Maps into One Dimension
    Flatten(),

    # Fully Connected Layer
    Dense(128, activation='relu'),

    Dropout(0.3),

    # Output Layer
    Dense(1, activation='sigmoid')
])

# Display Model Architecture
model.summary()

# Compile CNN Model

model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

# Train CNN Model

history = model.fit(X_train, y_train,epochs=10,batch_size=128,validation_split=0.2)

# Evaluate CNN Model

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("\nTest Results:")
print("Test Loss:", test_loss)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Model Performance Evaluation

from sklearn.metrics import classification_report, confusion_matrix

# Predict Test Images
y_pred = model.predict(X_test)

# Convert Probabilities into Class Labels
y_pred = (y_pred > 0.5).astype(int)

# Classification Report
print("Classification Report:")
print(classification_report(y_test,y_pred,target_names=["Normal", "Anomaly"]))

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save CNN Model

model.save("industrial_quality_model.keras")

print("Model Saved Successfully!")

