import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Ensure models directory exists
os.makedirs(r'E:/ML_Training/models', exist_ok=True)

# Data generators with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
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

# Load pretrained MobileNetV3
base_model = MobileNetV3Small(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base layers initially

# Add custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(4, activation='softmax')(x)  # 4 classes

# Create model
model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train with explicit steps and increased epochs
history = model.fit(
    train_generator,
    steps_per_epoch=68,  # 1097 // 16
    validation_data=val_generator,
    validation_steps=135 // 16 + 1,  # 9 steps for 135 samples
    epochs=10
)

# Save the model in native Keras format
model.save(r'E:/ML_Training/models/machine_classifier_augmented.keras')
print("Model trained and saved at E:/ML_Training/models/machine_classifier_augmented.keras")