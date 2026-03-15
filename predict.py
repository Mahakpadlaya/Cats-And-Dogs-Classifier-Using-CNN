from PIL import Image
import torch
import torchvision.transforms as transforms

from models.cnn_model import CatDogCNN

model = CatDogCNN()
model.load_state_dict(torch.load('cat_dog_cnn.pth'))
model.eval()


transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

img = Image.open('images/dog.png')

img = transform(img).unsqueeze(0)


with torch.no_grad():
    output = model(img)
    _, predicted = torch.max(output , 1)
classes = ['Cat' , 'Dog']
print(f"Predicted Animal: {classes[predicted.item()]}")