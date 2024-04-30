import torch
from torch import optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import sys
sys.path.append('D:\\Repo\\Vision_Transformer\\DETR') 
from detr import DETR 
from DSPrep import CustomDataset
from scipy.optimize import linear_sum_assignment
from torch.utils.tensorboard import SummaryWriter
# sys.path.append('D:\\Repo\\Vision_Transformer\\Debug') 
# from dbg import show_images

# Initialize the writer for tensorboard
writer = SummaryWriter('runs/detr_training_experiment')


def collate_fn(batch):
    """
    Custom collate function to handle batches of images, bounding boxes, and labels.
    Args:
        batch: List of tuples with (image, (boxes, classes)).
    Returns:
        Tuple of tensors (images, boxes, classes) where boxes and classes are lists of tensors.
    """
    images = [item[0] for item in batch]
    all_boxes = [item[1][0] for item in batch]
    all_classes = [item[1][1] for item in batch]
    
    images = torch.stack(images, dim=0)  # Stack images as they should have the same size after transformation

    return images, all_boxes, all_classes


# define match loss for excessive detected objects
def hungarian_matcher(pred_logits, pred_boxes, target_boxes, target_classes):
    num_queries, num_classes = pred_logits.shape[0], pred_logits.shape[1]
    costs = []
    for logits, boxes, t_boxes, t_classes in zip(pred_logits, pred_boxes, target_boxes, target_classes):
        if t_boxes.nelement() == 0:
            # Handle case with no target boxes
            row_ind, col_ind = torch.tensor([]), torch.tensor([])
        else:
            probas = F.softmax(logits, dim=-1)
            class_cost = -probas[:, t_classes]  # Cross-entropy is maximized when the predicted logit is highest for the target class
            bbox_cost = torch.cdist(boxes, t_boxes, p=1)
            cost = 5.0 * class_cost + 1.0 * bbox_cost
            row_ind, col_ind = linear_sum_assignment(cost.cpu().detach().numpy())
            row_ind, col_ind = torch.tensor(row_ind), torch.tensor(col_ind)
        costs.append((row_ind, col_ind))
    return costs

# define loss function
def calculate_loss(pred_logits, pred_boxes, targets):
    total_loss = 0
    matched_indices = hungarian_matcher(pred_logits, pred_boxes, target_boxes, target_classes)
    for (logits, boxes), (t_boxes, t_classes), (matched_row_indices, matched_col_indices) in zip(zip(pred_logits, pred_boxes), targets, matched_indices):
        if len(matched_row_indices) and len(matched_col_indices):  # Ensure there are matched indices
            cls_loss = F.cross_entropy(logits[matched_row_indices], t_classes[matched_col_indices])
            reg_loss = F.smooth_l1_loss(boxes[matched_row_indices], t_boxes[matched_col_indices])
            total_loss += cls_loss + reg_loss
        else:
            # Handle cases with no matches; possibly add a nominal loss or continue
            continue
    return total_loss / len(pred_logits) if len(pred_logits) > 0 else 0

# Use gpu if possible, else cpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize the model
detr = DETR(num_classes=10, num_queries=30).to(device)
optimizer = optim.Adam(detr.parameters(), lr=1e-4)

print("Current device:", device) # debug print to see the device being used now

# Setup Dataset and DataLoader
cls_labels = ['Pedestrian', 'Car', 'Van', 'Truck', 'Person_sitting', 'Cyclist', 'Tram', 'Misc', 'DontCare']
dataset = CustomDataset('E:\\DataSet\\KITTI_Vision_Benchmark\\training\\image_2', 'E:\\DataSet\\KITTI_Vision_Benchmark\\label_2', cls_labels)
data_loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)



# Training loop
for epoch in range(10):
    for images, target_boxes_list, target_classes_list in data_loader:
        images = images.to(device)
        target_boxes = [tb.to(device) for tb in target_boxes_list]
        target_classes = [tc.to(device) for tc in target_classes_list]
        targets = list(zip(target_boxes, target_classes))

        optimizer.zero_grad()
        logits, boxes = detr(images)
        loss = calculate_loss(logits, boxes, targets)
        loss.backward()
        optimizer.step()

        # Log loss
        #writer.add_scalar('Loss/train', loss.item(), epoch * len(data_loader) + i)
        
        # Optionally log model parameters and gradients
        #for name, param in detr.named_parameters():
        #    writer.add_histogram(f'{name}/grads', param.grad, epoch)
        #    writer.add_histogram(f'{name}/params', param, epoch)

        print(f"Epoch {epoch+1}, Loss: {loss.item()}")
        #writer.add_scalar('Loss/epoch', loss.item(), epoch)

#writer.close()


# save the trained weights
torch.save(detr.state_dict(), 'D:\\Repo\\Vision_Transformer\\Training\\TrainedWeights\\TrainedWeights.pth')