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
    st.image(flower_image,caption="Is This the flower you gave me >.<! ",width=200)
    #Changing into numpy array
    flower_image_array = np.array(flower_image)/255.0
    # Adding extra dimension as model expects a batch
    flower_image_array = np.expand_dims(flower_image_array, axis=0)


    predicted_flower_class = flower_model.predict(flower_image_array)
    predicted_flower_class = flower_class[np.argmax(predicted_flower_class)] #matching flower class
    st.write(f"Is this {predicted_flower_class} for me?")

