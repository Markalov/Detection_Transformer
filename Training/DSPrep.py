import torch
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor
from torchvision.transforms.functional import pad, to_tensor
from PIL import Image
import os

class CustomDataset(Dataset):
    def __init__(self, image_dir, label_dir, class_labels=['Pedestrian', 'Car', 'Van', 'Truck', 'Person_sitting', 'Cyclist', 'Tram', 'Misc', 'DontCare']):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.images = os.listdir(image_dir)
        self.class_labels = class_labels
        self.to_tensor = ToTensor()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.images[idx])
        label_name = os.path.join(self.label_dir, self.images[idx].replace('.png', '.txt'))

        image = Image.open(img_name).convert("RGB")
        image = resize_image(image)  # Resize and pad/crop the image as necessary
        boxes, classes = self.load_labels(label_name)

        return image, (boxes, classes)

    def load_labels(self, label_path):
        boxes = []
        classes = []
        with open(label_path, 'r') as file:
            lines = file.readlines()
            for line in lines:
                parts = line.split()
                class_label = parts[0]
                bbox = [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]  # x_min, y_min, x_max, y_max
                if class_label in self.class_labels:
                    boxes.append(bbox)
                    classes.append(self.class_labels.index(class_label))
        return torch.tensor(boxes), torch.tensor(classes)
    
def resize_image(image, target_width=1242, target_height=376):
    # Convert PIL image to tensor for manipulation
    image = to_tensor(image)
    
    # Current size of the image
    current_height = image.shape[1]
    current_width = image.shape[2]
    
    # Calculate padding and cropping
    top_pad = max(target_height - current_height, 0) // 2
    left_pad = max(target_width - current_width, 0) // 2
    right_pad = max(target_width - current_width, 0) - left_pad
    bottom_pad = max(target_height - current_height, 0) - top_pad

    # Pad if necessary
    if top_pad > 0 or left_pad > 0 or right_pad > 0 or bottom_pad > 0:
        image = pad(image, (left_pad, top_pad, right_pad, bottom_pad), fill=0)
    
    # Crop if necessary
    if current_width > target_width or current_height > target_height:
        start_x = (current_width - target_width) // 2
        start_y = (current_height - target_height) // 2
        image = image[:, start_y:start_y+target_height, start_x:start_x+target_width]

    return image
