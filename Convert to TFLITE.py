import tensorflow as tf

# Load the trained model (replace with your actual model path)
model_path = r'E:/ML_Training/models/enhanced_weaker_model.keras'  # or .keras
model = tf.keras.models.load_model(model_path)

# Convert to TFLite with optimizations
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # Enables default optimizations like quantization
converter.target_spec.supported_types = [tf.float16]  # Optional: Use float16 for smaller size (if supported)
tflite_model = converter.convert()

# Save the TFLite model
output_path = r'E:/ML_Training/models/machine_classifier.tflite'
with open(output_path, 'wb') as f:
    f.write(tflite_model)

print(f"Model converted to TFLite and saved at {output_path}")
