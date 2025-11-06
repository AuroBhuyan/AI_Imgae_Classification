import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Loading the saved flower model
flower_model = load_model("src/flower_model.h5")

# flower class name in the same order as one-hot labels
flower_class = ["daisy","dandelion","rose","sunflower","tulip"] 

# Streamlit app title and description
st.title("Flower Classification")
st.write("Give me a flower")

# user input image
flower_given = st.file_uploader("Choose a flower Image",type=["jpg","jpeg","png"])
if flower_given is not None:
    flower_image = Image.open(flower_given)
    flower_image = flower_image.resize((64,64)) #Converting into same dimensions as model training
    st.image(flower_image,caption="Is This a flower?",width=200)
    #Changing into numpy array
    flower_image_array = np.array(flower_image)/255.0
    # Adding extra dimension as model expects a batch
    flower_image_array = np.expand_dims(flower_image_array, axis=0)

    # Model prediction
    predicted_flower_probs = flower_model.predict(flower_image_array)[0]  # geting softmax probabilities
    predicted_flower_conf = np.max(predicted_flower_probs)
    predicted_flower_index = np.argmax(predicted_flower_probs)

    # Logic to check if image not a flower based on a threshold confidence
    CONFIDENCE_THRESHOLD = 0.55  
    if predicted_flower_conf < CONFIDENCE_THRESHOLD:
        st.write("Sorry I Only Like daisy,dandelion,rose,sunflower,tulip")
    else:
        predicted_flower_class = flower_class[predicted_flower_index]
        st.write(f"Thank You For the {predicted_flower_class}!")
