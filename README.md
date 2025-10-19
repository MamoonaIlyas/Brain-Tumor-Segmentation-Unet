# 🧠 Brain Tumor Segmentation from MRI Scans (U-Net)

This project develops an automated system for segmenting brain tumors and their sub-regions from multi-modal MRI scans using a **U-Net** deep learning architecture built with TensorFlow/Keras.

---

## 🎯 Key Functionality

* **Model:** U-Net implementation for semantic segmentation.
* **Data:** Processes BraTS dataset multi-modal MRI scans (T1, T1c, T2, FLAIR).
* **Evaluation:** Uses Dice Coefficient and IoU to measure segmentation accuracy.
* **Interface:** Includes a basic user interface (`app.py`) for viewing results.

---

## 🛠️ Tools & Technologies

* **Deep Learning:** TensorFlow / Keras
* **Language:** Python
* **Libraries:** NumPy, OpenCV, Matplotlib
* **Dataset:** BraTS (Brain Tumor Segmentation)

---

## 📁 Project Structure

The project follows a standard Deep Learning structure:

Brain_Segmentation_Tumor/ │ ├─ data/ │ └─ brain_tumor_dataset/ 
# Raw BraTS dataset files go here.
├─ models/ │ └─ brain_tumor_classification.h5 
# Saved model weights. 
├─ notebooks/ 
# Experimentation and EDA (Exploratory Data Analysis). 
├─ src/ 
# Source Code │ 
├─ data_preprocesses.py 
# Functions for data loading and normalization. 
│ └─ model.py 
# U-Net model definition. 
├─ app.py 
# Main GUI script. 
├─ train.py 
# Script to initiate model training. 
└─ requirements.txt 

# List of all Python dependencies.

---

## ⚡ Setup Instructions

1.  **Clone the repository:**
    ```bash
    git clone <repo-url>
    cd Brain_Segmentation_Tumor
    ```

2.  **Create and activate a Python environment:**
    ```bash
    python -m venv venv
    
    # For Windows PowerShell:
    .\venv\Scripts\Activate
    ```

3.  **Install all dependencies:**
    ```bash
    pip install -r requirements.txt
    # This installs TensorFlow, Keras, etc.
    ```

4.  **Prepare the Dataset:**
    * Place the downloaded BraTS dataset files into the **`data/brain_tumor_dataset/`** folder.

5.  **Train the Model:**
    ```bash
    python train.py
    ```
    *(Note: Training is resource-intensive and requires significant GPU power.)*

6.  **Run the User Interface:**
    ```bash
    python app.py
    ```
    * This launches the application to view segmentation results from the trained model.
    