import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load model
model = tf.keras.models.load_model("models/malaria_model.h5")

# Test dataset path
test_dir = "dataset_split/test"

IMG_SIZE = 64
BATCH_SIZE = 32

# Data generator
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# Predictions
pred_probs = model.predict(test_generator)
preds = (pred_probs > 0.5).astype(int).reshape(-1)

true_labels = test_generator.classes
class_names = list(test_generator.class_indices.keys())

# Classification Report
print("\n=== Classification Report ===")
print(classification_report(true_labels, preds, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(true_labels, preds)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()