import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

import sys
sys.path.append('D:\\Repo\\Vision_Transformer\\DETR') 
from detr import DETR  # Adjust the import based on your file structure

def load_model():
    model = DETR(num_classes=10)  # Update the number of classes accordingly
    # Load model weights (if you have a pretrained model)
    # model.load_state_dict(torch.load('path_to_model_weights.pth'))
    model.eval()
    return model

def visualize_and_save(image, probs, bboxes, save_path):
    fig, ax = plt.subplots(1)
    ax.imshow(image)
    classes = ['Car', 'Van', 'Truck', 'Pedestrian', 'Person_sitting', 'Cyclist', 'Tram', 'Misc', 'DontCare']
    
    # Ensure bboxes is squeezed correctly to remove the singleton batch dimension
    bboxes = bboxes.squeeze(1)  # Changes shape from [30, 1, 4] to [30, 4]
    
    for prob, bbox in zip(probs, bboxes):
        # Unpack the bbox coordinates
        x, y, w, h = bbox
        rect = patches.Rectangle((x, y), w, h, linewidth=1, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        label = classes[prob.argmax()]
        plt.text(x, y, f'{label}: {prob.max():.2f}', bbox=dict(facecolor='yellow', alpha=0.5))
    
    plt.axis('off')
    plt.savefig(save_path)
    plt.show()

def main(image_path, save_path):
    model = load_model()
    image = Image.open(image_path).convert("RGB")
    image_tensor = torch.Tensor(np.array(image)).permute(2, 0, 1).unsqueeze(0)  # Convert to tensor and add batch dimension

    with torch.no_grad():
        logits, bboxes = model(image_tensor)
    
    # Assuming softmax applied in postprocess or model output
    probs = torch.nn.functional.softmax(logits, dim=-1)
    visualize_and_save(image, probs, bboxes, save_path)

if __name__ == "__main__":
    image_path = 'E:\\DataSet\\KITTI_Vision_Benchmark\\training\\image_2\\000000.png'
    save_path = 'D:\\Repo\\Vision_Transformer\\DETR\\Visu\\000000.png'
    main(image_path, save_path)
