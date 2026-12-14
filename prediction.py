from tensorflow.keras.models import load_model

model = load_model('best_date_palm_leaf_disease_model.h5')

from tensorflow.keras.preprocessing import image
import numpy as np

img_height, img_width = 150, 150
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(img_height, img_width))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # rescale like in training
    return img_array

def predict_image(img_path):
    img_array = preprocess_image(img_path)
    prediction = model.predict(img_array)
    return prediction


class_labels = ['healthy', 'white scale disease- stage1', 'white scale disease- stage2', 'white scale disease- stage2']  # Replace with actual class names

def interpret_prediction(prediction):
    predicted_class_index = np.argmax(prediction)
    predicted_class_label = class_labels[predicted_class_index]
    return predicted_class_label

img_path = 'dataset/test/ws-stage2/wsphase2-6.jpg'  
prediction = predict_image(img_path)
print(prediction)
predicted_class = interpret_prediction(prediction)
print(f'The predicted class is: {predicted_class}')
