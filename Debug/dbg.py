import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from torchvision.transforms.functional import to_pil_image

def show_images(images_tensor):
    # Check if images need to be normalized
    if images_tensor.max() <= 1.0:
        images_tensor = images_tensor * 255  # Assuming the tensor is normalized [0, 1]

    # Convert to PIL Image to handle normalization and channel order
    images = make_grid(images_tensor, nrow=2)  # Organize images in a grid
    images = to_pil_image(images)  # Convert to PIL for easy viewing

    # Display the images
    plt.figure(figsize=(12, 5))  # Increase figure size for better visibility
    plt.imshow(images)
    plt.axis('off')  # Turn off axis numbers and ticks
    plt.show()

# Example usage
# Assuming 'data' is your tensor [2, 3, 376, 1242]
data = torch.rand(2, 3, 376, 1242)  # Example tensor, replace this with your actual tensor
show_images(data)