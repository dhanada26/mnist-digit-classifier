import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

transform = transforms.ToTensor()

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

print(f"Training samples: {len(train_data)}")
print(f"Testing samples: {len(test_data)}")

image, label = train_data[0]
print(f"Image shape: {image.shape}")
print(f"Label: {label}")

plt.imshow(image.squeeze(), cmap='gray')
plt.title(f"Label: {label}")
plt.show()
from torch.utils.data import DataLoader

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

images, labels = next(iter(train_loader))
print(f"Batch image shape: {images.shape}")
print(f"Batch label shape: {labels.shape}")