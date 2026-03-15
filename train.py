import torch
import torchvision.transforms as transforms
import torch
from models.cnn_model import CatDogCNN
import torch.nn as nn
import torch.optim as optim
import torchvision


#tranforming image to tensor and normalizing it

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

#Loading the dataset

train_data = torchvision.datasets.ImageFolder(
    root = './train',
    transform = transform
)

train_loader = torch.utils.data.DataLoader(
    train_data,
    batch_size = 32,
    shuffle = True
)

#Loading the model

model = CatDogCNN()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

#Running the training loop

for epoch in range(10):
    for images , labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs , labels)
        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

    print(f"Epoch {epoch+1}/10 , Loss: {loss.item():.4f}")

torch.save(model.state_dict() , 'cat_dog_cnn.pth')

