import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

import torch
import torchvision.transforms as transforms

from models.cnn_model import CatDogCNN


# Load trained model
model = CatDogCNN()
model.load_state_dict(torch.load("cat_dog_cnn.pth"))
model.eval()

classes = ["Cat", "Dog"]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])


# Create window
window = tk.Tk()
window.title("Cats vs Dogs Classifier using CNN")

window.geometry("400x500")
title_label = tk.Label(
    window,
    text="Cats And Dogs Classifier Using CNN",
    font=("Arial", 16, "bold")
)

title_label.pack(pady=10)

# Image preview label
image_label = tk.Label(window)
image_label.pack(pady=20)

prediction_label = tk.Label(window, text="Prediction: ", font=("Arial",14))
prediction_label.pack()


# Global variable
img_path = None


# Upload image
def upload_image():
    
    global img_path

    img_path = filedialog.askopenfilename()

    img = Image.open(img_path)

    img = img.resize((250,250))

    img = ImageTk.PhotoImage(img)

    image_label.configure(image=img)
    image_label.image = img


# Predict function
def predict():

    img = Image.open(img_path).convert("RGB")

    img = transform(img).unsqueeze(0)

    with torch.no_grad():

        output = model(img)

        _, predicted = torch.max(output,1)

    prediction_label.config(
        text=f"Prediction: {classes[predicted.item()]}"
    )


# Buttons
upload_btn = tk.Button(window, text="Upload Image", command=upload_image)
upload_btn.pack(pady=10)

predict_btn = tk.Button(window, text="Predict", command=predict)
predict_btn.pack(pady=10)


window.mainloop()