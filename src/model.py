import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout, Input
from tensorflow.keras import Model

def build_classification_model(input_shape=(128, 128, 3)):
    """
    Builds a classification model using a pre-trained VGG16 base.
    """
    # Load the VGG16 model with pre-trained ImageNet weights, excluding the top layers
    base_model = VGG16(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))
    
    # Freeze the base model to prevent its weights from being updated during training
    base_model.trainable = False
    
    # Create a new model on top of the pre-trained base
    x = base_model.output
    x = Flatten()(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    
    # This is the model we will train
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model