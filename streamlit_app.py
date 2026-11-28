
import streamlit as st, joblib, numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

@st.cache_resource
def load_model():
    return joblib.load("fashion_model.joblib")

model = load_model()
names = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]

st.title("Fashion Item Image Classifier")
file = st.file_uploader("Upload a clothing image", type=["png","jpg","jpeg"])
invert = st.checkbox("Invert colors (tick if the item is dark on a white background)")

if file is not None:
    img = Image.open(file).convert("L")
    st.image(img, caption="Uploaded image", width=200)
    im = img.resize((28, 28))
    if invert:
        im = ImageOps.invert(im)
    f = hog(np.array(im), orientations=9, pixels_per_cell=(7,7), cells_per_block=(2,2)).reshape(1, -1)
    st.success("Predicted class: " + names[int(model.predict(f)[0])])
