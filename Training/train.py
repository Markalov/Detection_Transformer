import torch
import os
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
sys.path.append('D:\\Repo\\Vision_Transformer\\DataVisualization') 
from VisuInput import visualize_sample


# Image dimensions
IMG_WIDTH = 1242
IMG_HEIGHT = 376

# Define how frequent the loss should be logged and printed, in unit batch
update_frequency = 20

# Initialize the writer for tensorboard
writer = SummaryWriter('runs/detr_training_experiment')



# Store data in checkpoint after 1 epoch is finished
checkpoint_dir = 'D:\\Repo\\Vision_Transformer\\Training\\Checkpoints'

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

'''
used to scale up the DETR output to image coordiantes, but not normally used
def scale_boxes(boxes, width, height):
    """ Scale normalized bbox coordinates to image pixel dimensions. """
    # boxes is assumed to have shape [batch_size, num_boxes, 4] where each box is [x1, y1, x2, y2]
    scaled_boxes = boxes.clone()  # Make a copy to avoid modifying the original boxes
    scaled_boxes[..., 0] = boxes[..., 0] * width   # Scale x1
    scaled_boxes[..., 1] = boxes[..., 1] * height  # Scale y1
    scaled_boxes[..., 2] = boxes[..., 2] * width   # Scale x2
    scaled_boxes[..., 3] = boxes[..., 3] * height  # Scale y2
    return scaled_boxes
'''
def normalize_boxes(boxes_list, width, height):
    """
    Normalize a list of bounding box tensors.
    Args:
        boxes_list (list of Tensors): List where each tensor contains boxes for a batch element.
        width (int): The width of the image.
        height (int): The height of the image.
    Returns:
        list of Tensors: Each tensor contains normalized bounding boxes.
    """
    normalized_boxes_list = []
    for boxes in boxes_list:
        # Normalize the boxes
        normalized_boxes = boxes.clone()  # Clone to avoid modifying the original
        normalized_boxes[:, 0] = boxes[:, 0] / width   # Normalize x_min
        normalized_boxes[:, 1] = boxes[:, 1] / height  # Normalize y_min
        normalized_boxes[:, 2] = boxes[:, 2] / width   # Normalize x_max
        normalized_boxes[:, 3] = boxes[:, 3] / height  # Normalize y_max
        normalized_boxes_list.append(normalized_boxes)
    return normalized_boxes_list

# define match loss for excessive detected objects
def hungarian_matcher(pred_logits, pred_boxes, target_boxes, target_classes):
    costs = []
    matches = []
    for logits, boxes, t_boxes, t_classes in zip(pred_logits, pred_boxes, target_boxes, target_classes):
        if t_boxes.nelement() == 0:
            # Handle case with no target boxes
            row_ind = col_ind = torch.empty(0, dtype=torch.long, device=logits.device)
        else:
            probas = F.softmax(logits, dim=-1)
            class_cost = -probas[:, t_classes]  # Maximize the probability of the target class
            bbox_cost = torch.cdist(boxes, t_boxes, p=1)
            cost = 5.0 * class_cost + 1.0 * bbox_cost
            
            # Using PyTorch for the Hungarian algorithm (linear_sum_assignment)
            row_ind, col_ind = linear_sum_assignment_torch(cost)
        
        costs.append((row_ind, col_ind))
        matches.append((boxes[row_ind], logits[row_ind]))  # Save matched predictions
    return costs, matches

def linear_sum_assignment_torch(cost_matrix):
    # Placeholder for a PyTorch-compatible Hungarian algorithm
    # For now, we'll convert to numpy, solve, then convert back to torch.
    # This needs to be replaced with a pure PyTorch implementation.
    cost_matrix_np = cost_matrix.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost_matrix_np)
    return torch.tensor(row_ind, device=cost_matrix.device), torch.tensor(col_ind, device=cost_matrix.device)

# define loss function
def calculate_loss(pred_logits, pred_boxes, targets):
    total_loss = 0
    target_boxes_list, target_classes_list = zip(*targets)  # Unpack the list of tuples into two lists
    normed_target_boxes_list = normalize_boxes(target_boxes_list, IMG_WIDTH, IMG_HEIGHT)

    for pred_logits_single, pred_boxes_single, normed_target_boxes_single, target_classes_single in zip(pred_logits, pred_boxes, normed_target_boxes_list, target_classes_list):
        matched_indices, matched_predictions = hungarian_matcher(pred_logits_single.unsqueeze(0), pred_boxes_single.unsqueeze(0), normed_target_boxes_single.unsqueeze(0), target_classes_single.unsqueeze(0))
        # Ensure there are matched indices
        if matched_indices[0][0].numel() > 0 and matched_indices[0][1].numel() > 0:
            cls_loss = F.cross_entropy(pred_logits_single[matched_indices[0][0]], target_classes_single[matched_indices[0][1]])
            reg_loss = F.smooth_l1_loss(pred_boxes_single[matched_indices[0][0]], normed_target_boxes_single[matched_indices[0][1]])
            total_loss += cls_loss + reg_loss

    # Return both the average loss and the matched predictions for visualization
    return total_loss / len(pred_logits) if len(pred_logits) > 0 else 0, matched_predictions


# Use gpu if possible, else cpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize the model
detr = DETR(num_classes=10, num_queries=30).to(device)
# Initialize optimizer
optimizer = optim.Adam(detr.parameters(), lr=1e-6)

# Initialize the learning rate scheduler
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=1, verbose=True)

# Path to your checkpoint
checkpoint_path = 'D:\\Repo\\Vision_Transformer\\Training\\Checkpoints\\detr_epoch_22.pth'  # change the path to the intermediate learned results

# Load the checkpoint to train from last saved status
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    detr.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    for g in optimizer.param_groups:
        g['lr'] = 1e-3  # Set manually a new learning rate
    start_epoch = checkpoint['epoch'] + 1
else:
    start_epoch = 0

# print("Current device:", device) # debug print to see the device being used now

# Setup Dataset and DataLoader
cls_labels = ['Pedestrian', 'Car', 'Van', 'Truck', 'Person_sitting', 'Cyclist', 'Tram', 'Misc', 'DontCare']
dataset = CustomDataset('E:\\DataSet\\KITTI_Vision_Benchmark\\training\\image_2', 'E:\\DataSet\\KITTI_Vision_Benchmark\\label_2', cls_labels)
data_loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)



# Training loop
for epoch in range(start_epoch, 30):
    total_loss = 0
    print("Current learning rate is:", optimizer.param_groups[0]['lr'])
    for i, (images, target_boxes_list, target_classes_list) in enumerate(data_loader):
        images = images.to(device)
        target_boxes = [tb.to(device) for tb in target_boxes_list]
        target_classes = [tc.to(device) for tc in target_classes_list]
        targets = list(zip(target_boxes, target_classes))
        
        '''
        # check shape of training data
        print("Image shape is:", images.shape)
        for idx, (t_boxes, t_classes) in enumerate(zip(target_boxes_list, target_classes_list)):
            print(f"Batch {idx}: label box shape is:", t_boxes.shape)
            print(f"Batch {idx}: label class length is:", len(t_classes))
        '''


        optimizer.zero_grad()
        # forward propagation to get predictions
        logits, boxes = detr(images)

        # find the matches between 30 predictions and label then calculate loss
        loss, matches= calculate_loss(logits, boxes, targets)
        
        '''
        # debug check the content of input images, labels against matching predict boxes and classes
        visualize_sample(images[0], target_boxes[0], target_classes[0], matches[0][0], matches[0][1], cls_labels)
        '''

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        

        

        if i % update_frequency == 0:  # Reduce frequency of logging to every 20 batches
            # Log loss
            writer.add_scalar('Loss/train', (loss.item()*1000), epoch * len(data_loader) + i) #scale the loss in the visualization to better see it
            # print loss
            print(f"Epoch {epoch}, Batch {i}, Loss: {loss.item()*1000}") #scale the loss in the visualization to better see it
        
    # Logging and learning rate adjustment
    average_loss = total_loss / len(data_loader)
    scheduler.step(average_loss)

    # Logging the learning rate
    current_lr = optimizer.param_groups[0]['lr']
    writer.add_scalar('Learning Rate', current_lr, epoch * len(DataLoader(dataset)) + i)

    scaled_average_loss = average_loss*1000 # scale the loss in visualization to better see it
    writer.add_scalar('Loss/epoch', scaled_average_loss, epoch)
    print(f"Epoch {epoch+1}, Average Loss: {scaled_average_loss}")

    # Save checkpoint after each epoch
    checkpoint_path = os.path.join(checkpoint_dir, f'detr_epoch_{epoch}.pth')
    torch.save({
        'epoch': epoch,
        'model_state_dict': detr.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss.item(),
    }, checkpoint_path)

writer.close()


# save the trained weights
torch.save(detr.state_dict(), 'D:\\Repo\\Vision_Transformer\\Training\\TrainedWeights\\TrainedWeights.pth')