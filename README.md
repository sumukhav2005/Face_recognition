# Face Recognition & Identity Management System

A full-stack facial recognition web application built with Flask, OpenCV, TensorFlow/Keras, and MongoDB. It allows users to register individuals with multi-angle photos, train a custom Convolutional Neural Network (CNN) on the registered profiles, and identify unknown faces with confidence scoring.

---

## How It Works

```
[Web UI: Upload Photos] 
       │
       ▼
[MongoDB Storage (Binary Image Data)] 
       │
       ▼
[Image Preprocessing (OpenCV: 128x128, Normalization)]
       │
       ▼
[CNN Model Training (Conv2D + MaxPooling + Dropout + Dense)] 
       │
       ▼
[Saved Model: model/face_model.h5] 
       │
       ▼
[Face Identification & Database Record Match]
```

1. **User Registration**:
   - Collects personal details (Name, Age, Occupation, Phone, Address) along with facial images.
   - Assigns an incremental class label and saves raw binary images to MongoDB.

2. **Preprocessing**:
   - Reads image buffer bytes, decodes via OpenCV (`cv2.imdecode`), resizes to standard $128 \times 128$ resolution, and normalizes pixel values to the $[0, 1]$ range.

3. **Model Training**:
   - Builds a 3-block CNN with feature extraction layers (`Conv2D`, `MaxPooling2D`, `Dropout`) and a `Dense` softmax classification head.
   - Automatically saves the trained weights to `model/face_model.h5`.

4. **Face Recognition**:
   - Preprocesses input query photo and evaluates it against the trained model.
   - Retrieves the predicted label index and confidence percentage.
   - Fetches the person's profile from MongoDB and displays verified identity card.

---

## Project Structure

```
Face/
├── app.py                 # Flask server routes (Register, Train, Recognize)
├── config.py              # MongoDB URI, DB names, Image size configs
├── train_model.py         # CNN training pipeline script
├── requirements.txt       # Python dependencies
├── .gitignore             # Ignored build and cache artifacts
├── utils/
│   ├── cnn_model.py       # Keras Sequential CNN architecture
│   ├── database.py        # MongoDB connection setup
│   └── preprocess.py      # OpenCV image decode & normalization
└── templates/
    ├── index.html         # Registration page
    ├── register.html      # Registration template
    ├── recognize.html     # Face recognition upload page
    └── result.html        # Profile match result view
```

---

## Prerequisites

- Python 3.9+
- MongoDB installed and running locally on default port `27017`

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Face
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure MongoDB is running:**
   ```bash
   mongod
   ```

4. **Run the application:**
   ```bash
   python app.py
   ```

5. Open `http://localhost:5000` in your web browser.

---

## Usage Workflow

1. Go to **Register** tab: Enter individual information and upload multiple face photos.
2. Click **Train Model** to train/update the CNN classifier with new data.
3. Go to **Recognize** tab: Upload a new face image to identify the person and view their full details.
