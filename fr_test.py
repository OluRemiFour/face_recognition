import cv2 as cv
import numpy as np
import os
import glob
import joblib

# Load the trained model
model_data = joblib.load('face_trained.pkl')
classifier = model_data['classifier']
people = model_data['people']
input_shape = model_data['input_shape']

# Load Haar cascade for face detection
haar_cascade = cv.CascadeClassifier('haar_face.xml')

# Directory containing test images
TEST_DIR = 'C:/Users/Dev/Desktop/faces/test'  # Create a test folder with images

def test_recognition():
    # Test on all images in the test directory
    for img_path in glob.glob(os.path.join(TEST_DIR, "*.*")):
        # Read and prepare the image
        img = cv.imread(img_path)
        if img is None:
            continue
            
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        
        # Detect faces in the image
        faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
        
        # Process each detected face
        for (x, y, w, h) in faces_rect:
            # Extract and preprocess the face ROI
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv.resize(face_roi, input_shape)  # Resize to match training size
            
            # Flatten and predict
            face_flattened = face_roi.reshape(1, -1)
            prediction = classifier.predict(face_flattened)
            confidence = classifier.predict_proba(face_flattened)
            
            # Get prediction results
            predicted_person = people[prediction[0]]
            confidence_level = np.max(confidence) * 100
            
            # Draw results on the image
            cv.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv.putText(img, f'{predicted_person} ({confidence_level:.1f}%)', 
                      (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            print(f'Predicted: {predicted_person} with confidence: {confidence_level:.1f}%')
        
        # Display the result
        cv.imshow('Face Recognition', img)
        key = cv.waitKey(0)
        
        # Press 'q' to quit, any other key to continue
        if key == ord('q'):
            break
    
    cv.destroyAllWindows()

# Alternative: Test on specific image
def test_single_image(img_path):
    img = cv.imread(img_path)
    if img is None:
        print(f"Could not load image: {img_path}")
        return
        
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    
    for (x, y, w, h) in faces_rect:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv.resize(face_roi, input_shape)
        face_flattened = face_roi.reshape(1, -1)
        
        prediction = classifier.predict(face_flattened)
        confidence = classifier.predict_proba(face_flattened)
        
        predicted_person = people[prediction[0]]
        confidence_level = np.max(confidence) * 100
                
        cv.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv.putText(img, f'{predicted_person} ({confidence_level:.1f}%)', 
                  (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        print(f'Predicted: {predicted_person} with confidence: {confidence_level:.1f}%')
    
    cv.imshow('Face Recognition Result', img)
    cv.waitKey(0)
    cv.destroyAllWindows()

# Run the test
if __name__ == "__main__":
    # Option 1: Test all images in a test directory
    test_recognition()
    
    # Option 2: Test a specific image
    test_image_path = 'C:/Users/Dev/Desktop/faces/fela-anikulapo/fmmof94kndub1.jpg'
    # test_single_image(test_image_path)