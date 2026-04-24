import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# 1. Load the model (cached so it only loads once)
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('my_image_classifier.h5')

model = load_my_model()
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

# 2. UI Elements
st.title("🚀 AI Image Classifier")
st.write("Upload an image, and the CNN will tell you what it is!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # 3. Preprocessing
    # The model expects a 32x32 image (if using CIFAR-10) and a batch dimension
    img = image.resize((32, 32))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0) # Make it (1, 32, 32, 3)

    # 4. Prediction
    if st.button('Classify'):
        prediction = model.predict(img_array)
        score = tf.nn.softmax(prediction[0])
        label = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)

        st.success(f"Prediction: **{label}**")
        st.info(f"Confidence: **{confidence:.2f}%**")
