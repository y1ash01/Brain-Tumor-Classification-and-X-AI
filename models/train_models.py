import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import Xception, InceptionV3, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
import sys

# Add root directory to path to allow absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocessing.preprocess import load_data

def build_model(base_model_class, input_shape=(224, 224, 3), num_classes=4):
    """
    Builds a transfer learning model using the specified base architecture.
    """
    # Load base model without top classification layer
    base_model = base_model_class(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # Freeze the base model layers
    base_model.trainable = False 
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model

def main():
    print("Loading and preprocessing training dataset...")
    X_train, y_train, labels = load_data('dataset/Training')
    y_train = to_categorical(y_train, num_classes=4)
    
    print("Loading and preprocessing validation dataset...")
    X_val, y_val, _ = load_data('dataset/Testing')
    y_val = to_categorical(y_val, num_classes=4)

    # Ensure models directory exists
    os.makedirs('models/saved_models', exist_ok=True)

    # Dictionary of models to train
    model_architectures = {
        'Xception': Xception,
        'InceptionV3': InceptionV3,
        'EfficientNetB0': EfficientNetB0
    }

    # Train each model
    epochs = 15
    batch_size = 32

    for name, arch in model_architectures.items():
        print(f"\n--- Training {name} ---")
        model = build_model(arch)
        
        # Train the model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        # Save the trained model
        model_path = f'models/saved_models/{name}_model.h5'
        model.save(model_path)
        print(f"Saved {name} to {model_path}")

if __name__ == "__main__":
    main()