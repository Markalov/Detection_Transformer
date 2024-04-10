import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

# Load the pre-trained ResNet50 model using the new weights parameter
resnet50 = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)

# Remove the final fully connected layer to get feature maps
modules = list(resnet50.children())[:-2]
resnet50 = torch.nn.Sequential(*modules)

# Set the model to evaluation mode
resnet50.eval()

# Define the standard preprocessing for input images
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load and preprocess the image
img = Image.open("E:\\DataSet\\KITTI_Vision_Benchmark\\testing\\image_2\\000000.png")
img = preprocess(img)
img = img.unsqueeze(0)  # Add a batch dimension

with torch.no_grad():  # No need to compute gradients
    feature_maps = resnet50(img)

#Verify the shape of the feature map
print(feature_maps.shape)