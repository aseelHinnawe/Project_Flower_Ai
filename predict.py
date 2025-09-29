import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import tensorflow_hub as hub

def process_image(image):
   
    image = tf.convert_to_tensor(image)
    image = tf.image.resize(image, (224, 224)) / 255.0
    return image.numpy()

def predict(image_path, model, top_k):
   
    im = Image.open(image_path).convert("RGB")
    image = np.asarray(im)
    processed_image = process_image(image)
    processed_image = np.expand_dims(processed_image, axis=0)  # Add batch dimension

    predictions = model.predict(processed_image)
    top_indices = np.argsort(predictions[0])[-top_k:][::-1]

    probs = predictions[0][top_indices]
    classes = [str(i) for i in top_indices]

    return probs, classes

def main():
    parser = argparse.ArgumentParser(description="Flower Classifier Prediction Script")
    parser.add_argument("image_path", help="Path to the image file")
    parser.add_argument("model_path", help="Path to the saved Keras model (.h5)")
    parser.add_argument("--top_k", type=int, default=5, help="Return top K predictions")
    parser.add_argument("--category_names", type=str, default=None,
                        help="Path to JSON file mapping labels to flower names")

    args = parser.parse_args()

    model = load_model(args.model_path, custom_objects={'KerasLayer': hub.KerasLayer})

    probs, classes = predict(args.image_path, model, args.top_k)

    if args.category_names:
        with open(args.category_names, 'r') as f:
            class_names = json.load(f)
        class_labels = [class_names.get(c, c) for c in classes]
    else:
        class_labels = classes

    print("Top Predictions:")
    for label, prob in zip(class_labels, probs):
        print(f"{label}: {prob*100:.2f}%")

if __name__ == "__main__":
    main()
