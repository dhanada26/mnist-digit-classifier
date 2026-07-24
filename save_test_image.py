from torchvision import datasets, transforms
from PIL import Image

test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

image_tensor, label = test_data[7]
image = transforms.ToPILImage()(image_tensor)
image.save('sample_digit.png')

print(f"Saved sample_digit.png — true label is {label}")