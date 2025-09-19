from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from io import BytesIO
from PIL import Image

app = FastAPI()

# Load your model (adjust path)
model = load_model("model/keras_model.h5")

# Labels of your model
labels = ["apple", "banana", "orange"]  # replace with your actual labels

@app.get("/")
def root():
    return {"message": "API is live. Use /predict to classify images."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(BytesIO(await file.read()))
    img = img.resize((224, 224))  # match your model's input size
    x = np.array(img)/255.0
    x = np.expand_dims(x, axis=0)

    preds = model.predict(x)
    class_index = np.argmax(preds[0])
    return {"prediction": labels[class_index], "confidence": float(preds[0][class_index])}
