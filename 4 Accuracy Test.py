# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator

# model = tf.keras.models.load_model(r'E:/ML_Training/models/optimized_weaker_model.keras')

# test_datagen = ImageDataGenerator(rescale=1./255)
# test_generator = test_datagen.flow_from_directory(
#     r'E:/ML_SPLIT/test',
#     target_size=(224, 224),
#     batch_size=32,
#     class_mode='categorical',
#     shuffle=False
# )

# evaluation = model.evaluate(test_generator, steps=test_generator.samples // test_generator.batch_size + 1)
# print(f"Test Loss: {evaluation[0]:.4f}")
# print(f"Test Accuracy: {evaluation[1]*100:.2f}%")

import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

model = tf.keras.models.load_model(r'E:/ML_Training/models/optimized_weaker_model.keras')
class_labels = ['3DPrinter', 'CNC', 'HydraulicPress', 'Lathe']
test_image_path = r'E:\ML Dataset - Master\My test\Test.jpg'  # Replace with actual filename

img = load_img(test_image_path, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

prediction = model.predict(img_array)
predicted_class = np.argmax(prediction, axis=1)
confidence = prediction[0][predicted_class[0]] * 100

print(f"Predicted Class: {class_labels[predicted_class[0]]}")
print(f"Confidence: {confidence:.2f}%")
for i, label in enumerate(class_labels):
    print(f"{label}: {prediction[0][i] * 100:.2f}%")