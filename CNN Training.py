import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Ensure models directory exists
os.makedirs(r'E:/ML_Training/models', exist_ok=True)

# Data generators with adjusted augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    r'E:/ML_SPLIT/train',
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    r'E:/ML_SPLIT/val',
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical'
)

# Verify dataset
print(f"Train samples: {train_generator.samples}, Steps per epoch: {train_generator.samples // train_generator.batch_size}")
print(f"Val samples: {val_generator.samples}, Validation steps: {val_generator.samples // val_generator.batch_size + 1}")

# Build an optimized enhanced CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(256, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.2),
    Dense(256, activation='relu'),
    Dropout(0.1),
    Dense(4, activation='softmax')  # 4 classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train with monitoring
print("Training started with fresh model weights.")
history = model.fit(
    train_generator,
    steps_per_epoch=68,  # Explicitly set to 1097 // 16
    validation_data=val_generator,
    validation_steps=135 // 16 + 1,  # 9 steps for 135 samples
    epochs=20
)

# Save the model in native Keras format
model.save(r'E:/ML_Training/models/optimized_weaker_model.keras')
print("Optimized weaker model trained and saved at E:/ML_Training/models/optimized_weaker_model.keras")