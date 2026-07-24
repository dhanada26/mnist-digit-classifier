from PIL import Image
import torch
from torchvision import transforms
from model import NeuralNet
import sys

image_path = sys.argv[1]

image = Image.open(image_path).convert('L')
image = image.resize((28, 28))

transform = transforms.ToTensor()
image_tensor = transform(image).unsqueeze(0)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = NeuralNet().to(device)
model.load_state_dict(torch.load('mnist_model.pth'))
model.eval()

image_tensor = image_tensor.to(device)

with torch.no_grad():
    output = model(image_tensor)
    predicted = torch.argmax(output, dim=1).item()

print(f"Predicted digit: {predicted}")