import os
import tensorflow as tf
import matplotlib.pyplot as plt
from src.model import build_classification_model
from src.data_preprocesses import create_image_dataset
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Set global parameters
EPOCHS = 25  # You can increase this further if needed

def main():
    print("Starting brain tumor classification model training...")

    # 1. Create the dataset
    train_dataset, val_dataset = create_image_dataset()
    if train_dataset is None or val_dataset is None:
        return

 # 2. Calculate class weights to handle data imbalance
    print("Calculating class weights for imbalanced data...")
    # Get the labels from the training dataset and flatten them
    labels = np.concatenate([y for x, y in train_dataset], axis=0).flatten()
    
    class_labels = np.unique(labels)
    class_weights_dict = compute_class_weight(
        class_weight='balanced',
        classes=class_labels,
        y=labels
    )
    # Create a dictionary with integer keys for the model.fit function
    class_weights = {int(label): weight for label, weight in zip(class_labels, class_weights_dict)}
    print("Class weights:", class_weights)


    # 3. Build the model
    model = build_classification_model(input_shape=(128, 128, 3))
    
    # 4. Compile the model
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=['accuracy']
    )
    
    model.summary()
    
    print("Starting model training...")

    # 5. Train the model with class weights
    history = model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=val_dataset,
        class_weight=class_weights # <-- This is the key change
    )
    
    print("Model training finished.")
    
    # 6. Save the trained model
    os.makedirs('models', exist_ok=True)
    model_save_path = os.path.join('models', 'brain_tumor_classification_model.h5')
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")
    
    # 7. Save a training history plot
    os.makedirs('reports', exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plot_path = os.path.join('reports', 'training_history.png')
    plt.savefig(plot_path)
    print(f"Training history plot saved to {plot_path}")

if __name__ == "__main__":
    main()