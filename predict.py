import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load trained model
model = tf.keras.models.load_model("models/malaria_model.h5")

# Image parameters
IMG_SIZE = 64

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        return "Parasitized", prediction
    else:
        return "Uninfected", 1 - prediction

# Test with sample image
if __name__ == "__main__":
    test_image_path = "dataset/Parasitized/C33P1thinF_IMG_20150619_114756a_cell_179.png"  # change if needed
    label, confidence = predict_image(test_image_path)
    print(f"Prediction: {label}, Confidence: {confidence:.2f}")