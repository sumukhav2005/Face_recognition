import os
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from bson.binary import Binary
from tensorflow.keras.models import load_model

from utils.database import collection
from utils.preprocess import preprocess_image
from train_model import train

app = Flask(__name__)

# Global model cache
cached_model = None

def get_model():
    global cached_model
    model_path = 'model/face_model.h5'
    if not os.path.exists(model_path):
        return None
    try:
        # Load or reload model
        cached_model = load_model(model_path)
        return cached_model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'GET':
        return render_template('index.html')

    name = request.form.get('name', '').strip()
    age = request.form.get('age', '').strip()
    job = request.form.get('job', '').strip()
    phone = request.form.get('phone', '').strip()
    address = request.form.get('address', '').strip()
    files = request.files.getlist('images')

    if not name or not age or not job:
        return render_template('index.html', error="Please fill in all required fields.")

    valid_images = [Binary(file.read()) for file in files if file and file.filename != '']
    if not valid_images:
        return render_template('index.html', error="Please upload at least one valid facial photo.")

    # Assign label as current count of registered persons
    label = collection.count_documents({})

    person = {
        'name': name,
        'age': age,
        'job': job,
        'phone': phone,
        'address': address,
        'label': int(label),
        'images': valid_images
    }
    
    collection.insert_one(person)
    return render_template('index.html', message=f"Person '{name}' registered successfully with {len(valid_images)} photos! Click 'Train Model' below to update the AI.")

@app.route('/train', methods=['POST'])
def train_route():
    success = train()
    if success:
        # Invalidate cached model so newly trained weights are loaded
        global cached_model
        cached_model = None
        return render_template('index.html', message="AI Model trained and updated successfully!")
    else:
        return render_template('index.html', error="Training failed. Ensure there is at least one registered person with photos in the database.")

@app.route('/recognize', methods=['GET', 'POST'])
def recognize():
    if request.method == 'GET':
        return render_template('recognize.html')

    model = get_model()
    if model is None:
        return render_template('recognize.html', error="Model is not trained yet! Please register persons and train the model first.")

    file = request.files.get('photo')
    if not file or file.filename == '':
        return render_template('recognize.html', error="Please select a photo to identify.")

    try:
        img_bytes = file.read()
        img = preprocess_image(img_bytes)
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)
        predicted_label = int(np.argmax(prediction[0]))
        confidence = float(np.max(prediction[0]))

        person = collection.find_one({"label": predicted_label})
        if person:
            return render_template("result.html", person=person, confidence=confidence)
        else:
            return render_template("recognize.html", error=f"Identified label #{predicted_label}, but no matching profile was found in the database.")

    except Exception as e:
        return render_template("recognize.html", error=f"Error during recognition: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
