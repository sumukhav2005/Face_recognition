import os
import numpy as np
from utils.preprocess import preprocess_image
from utils.database import collection
from utils.cnn_model import build_model

def train():
    X = []
    y = []
    
    persons = list(collection.find())
    if not persons:
        print("No registered persons found in the database. Please register faces first.")
        return False

    for person in persons:
        label = person.get('label')
        if label is None:
            continue
        
        images = person.get('images', [])
        for image_binary in images:
            try:
                img = preprocess_image(image_binary)
                X.append(img)
                y.append(int(label))
            except Exception as e:
                print(f"Error processing an image for {person.get('name', 'Unknown')}: {e}")

    if len(X) == 0:
        print("No valid images found for training.")
        return False

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    unique_classes = np.unique(y)
    num_classes = len(unique_classes)
    max_label = int(np.max(y)) + 1
    
    print(f"Training on {len(X)} images across {num_classes} registered persons (max label index: {max_label - 1})...")

    # The output units need to accommodate the max class label index
    model = build_model(max_label)
    
    epochs = 15 if len(X) < 50 else 10
    model.fit(X, y, epochs=epochs, batch_size=min(8, len(X)), verbose=1)

    os.makedirs('model', exist_ok=True)
    model.save('model/face_model.h5')
    print("Model trained and saved successfully at model/face_model.h5")
    return True

if __name__ == '__main__':
    train()
