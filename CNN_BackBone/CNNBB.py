import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models.resnet import ResNet50_Weights
from PIL import Image as PILImage
import numpy as np

class ModifiedResNet50(nn.Module):
    def __init__(self):
        super(ModifiedResNet50, self).__init__()
        original_resnet50 = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # We only need the layers up to layer1 for the desired output
        self.initial_layers = nn.Sequential(
            original_resnet50.conv1,
            original_resnet50.bn1,
            original_resnet50.relu,
            original_resnet50.maxpool,
            original_resnet50.layer1, 
            original_resnet50.layer2,
            original_resnet50.layer3,
            original_resnet50.layer4
        )
        
    def forward(self, x):
        x = self.initial_layers(x)
        return x

# Initialize and prepare the model
model = ModifiedResNet50()
model.eval()  # Set the model to inference mode
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

## Load and Process an image
def load_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((375, 1242)),  # Adjust as necessary
        transforms.ToTensor()
    ])
    image = PILImage.open(image_path).convert('RGB')
    image = transform(image)
    image = image.unsqueeze(0)  # Add batch dimension
    return image.to(device)

# Load an example image
image_path = 'E:\\DataSet\\KITTI_Vision_Benchmark\\training\\image_2\\000000.png'
image = load_image(image_path)

## Process the image through the model
with torch.no_grad():
    output = model(image)

## Save the output feature maps
def save_feature_maps(output, save_path):
    num_maps = output.shape[1]
    for i in range(num_maps):
        feature_map = output[0, i, :, :].detach().cpu().numpy()
        feature_map_normalized = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min())
        img = PILImage.fromarray(np.uint8(feature_map_normalized * 255), 'L')
        img.save(f'{save_path}/feature_map_{i+1}.png')

# Example usage
save_path = 'D:\\Repo\\Vision_Transformer\\CNN_BackBone\\Output'
save_feature_maps(output, save_path)
