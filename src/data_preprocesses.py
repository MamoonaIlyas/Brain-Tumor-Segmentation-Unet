import os
import tensorflow as tf

def create_image_dataset():
    """
    Creates a TensorFlow dataset from the 'brain_tumor_dataset' directory.
    Assumes a structure with 'yes' and 'no' subdirectories.
    """
    DATASET_DIR = os.path.join('data', 'brain_tumor_dataset')
    
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Dataset directory not found at {DATASET_DIR}")
        return None

    print("Creating image dataset from directory...")

    # Set image parameters
    IMG_HEIGHT = 128
    IMG_WIDTH = 128
    BATCH_SIZE = 32

    # Create training dataset
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        labels='inferred',
        label_mode='binary',
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        seed=123,
        validation_split=0.2,
        subset='training'
    )

    # Create validation dataset
    val_dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        labels='inferred',
        label_mode='binary',
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        seed=123,
        validation_split=0.2,
        subset='validation'
    )
    
    print("Dataset created successfully.")
    return train_dataset, val_dataset