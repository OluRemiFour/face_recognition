import cv2 as cv
import numpy as np
import os
import glob
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

DIR = 'C:/Users/Dev/Desktop/faces'
people = ['fela-anikulapo', 'malcom-x', 'mesut-ozil']
haar_cascade = cv.CascadeClassifier('haar_face.xml')

features = []
labels = []

def create_train():
    for person in people:
        label = people.index(person)
        person_path = os.path.join(DIR, person)

        # loop through all images in that folder
        for img in glob.glob(os.path.join(person_path, "*.*")):
            img_array = cv.imread(img)

            if img_array is None:
                continue  # skip invalid files

            gray = cv.cvtColor(img_array, cv.COLOR_BGR2GRAY)
          
            faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

            for (x, y, w, h) in faces_rect:
                faces_roi = gray[y:y+h, x:x+w]
                # Resize to consistent size
                faces_roi = cv.resize(faces_roi, (100, 100))
                features.append(faces_roi)
                labels.append(label)

    print(f"Training data created! {len(features)} faces found.")

create_train()


# Convert to numpy arrays
features = np.array(features)
labels = np.array(labels)

# Reshape features for sklearn (flatten images)
n_samples = features.shape[0]
X = features.reshape((n_samples, -1))  # Flatten each 100x100 image to 10000 features
y = labels

print(f"Data shape: {X.shape}, Labels shape: {y.shape}")

# Create and train the classifier
print("Training classifier...")
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)

# Save the trained model
model_data = {
    'classifier': knn,
    'people': people,
    'input_shape': (100, 100)  # Expected input size
}

joblib.dump(model_data, 'face_trained.pkl')
print("Training completed and model saved as 'face_trained.pkl'")

# Test the model with a sample
if len(features) > 0:
    sample = features[17].reshape(1, -1)
    prediction = knn.predict(sample)
    confidence = knn.predict_proba(sample)
    # print('prediction', prediction)
    # print('confidence', confidence)
    
    # Get the predicted person's name
    predicted_person = people[prediction[0]]
    print(f"Sample prediction: {predicted_person} with confidence {np.max(confidence):.2f}")
    
    # Load and display a sample image from the predicted person's folder
    person_path = os.path.join(DIR, predicted_person)
    
     # Get the first image from this person's folder
    sample_images = glob.glob(os.path.join(person_path, "*.*"))
    
    img = cv.imread(sample_images[0])
    cv.imshow(f'Predicted: {predicted_person}', img)
    
    cv.waitKey(5000)
    cv.destroyAllWindows()
    
# save features and label to use outside this file
    # np.save('features.npy', features)
    # np.save('labels.npy', labels)
# ----------------------------------------
