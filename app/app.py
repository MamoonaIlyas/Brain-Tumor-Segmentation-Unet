import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load the trained classification model
@st.cache_resource
def load_classification_model():
    model_path = 'models/brain_tumor_classification_model.h5'
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading the model: {e}")
        return None

# Function to preprocess the uploaded image
def preprocess_image(image):
    # Convert image to RGB (Streamlit handles various formats)
    img = image.convert('RGB')
    # Resize the image to match model input shape
    img = img.resize((128, 128))
    # Convert to a numpy array
    img_array = np.array(img)
    # The model expects a batch, so add a dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# --- Streamlit App Interface ---
st.set_page_config(page_title="Brain Tumor Classification App")
st.title("Brain Tumor Classification")
st.write("Upload an MRI image to check for the presence of a brain tumor.")

# Load the model
model = load_classification_model()

if model:
    uploaded_file = st.file_uploader("Choose an image file...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            # Display the uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', width='stretch')
            st.write("")
            st.write("Classifying...")
            
            # Preprocess and predict
            processed_image = preprocess_image(image)
            prediction = model.predict(processed_image)
            
            # Get the result
            score = tf.nn.sigmoid(prediction[0])
            
            if score > 0.5:
                st.markdown("### **Prediction: Tumor Detected**")
                st.markdown(f"Confidence: {100 * score[0]:.2f}%")
                st.markdown("It is recommended to consult with a medical professional for a diagnosis.")
            else:
                st.markdown("### **Prediction: No Tumor Detected**")
                st.markdown(f"Confidence: {100 * (1 - score[0]):.2f}%")

        except Exception as e:
            st.error(f"An error occurred during classification: {e}")
else:
    st.warning("Model could not be loaded. Please ensure the training script was run successfully and the model file exists.")