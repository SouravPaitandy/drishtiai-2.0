import torch
import torch.nn as nn
import torch.nn.functional as F

class SobelEdgeLoss(nn.Module):
    def __init__(self):
        super(SobelEdgeLoss, self).__init__()
        
        # Sobel filters for edge detection
        # Horizontal
        kernel_x = torch.tensor([[-1., 0., 1.], 
                                 [-2., 0., 2.], 
                                 [-1., 0., 1.]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        # Vertical
        kernel_y = torch.tensor([[-1., -2., -1.], 
                                 [0., 0., 0.], 
                                 [1., 2., 1.]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        
        # Apply across 3 channels (RGB) independently using depthwise convolution
        self.weight_x = nn.Parameter(data=kernel_x.repeat(3, 1, 1, 1), requires_grad=False)
        self.weight_y = nn.Parameter(data=kernel_y.repeat(3, 1, 1, 1), requires_grad=False)

    def forward(self, pred, target):
        # Calculate horizontal gradients
        pred_grad_x = F.conv2d(pred, self.weight_x, padding=1, groups=3)
        target_grad_x = F.conv2d(target, self.weight_x, padding=1, groups=3)
        
        # Calculate vertical gradients
        pred_grad_y = F.conv2d(pred, self.weight_y, padding=1, groups=3)
        target_grad_y = F.conv2d(target, self.weight_y, padding=1, groups=3)
        
        # L1 loss on gradients
        loss_x = F.l1_loss(pred_grad_x, target_grad_x)
        loss_y = F.l1_loss(pred_grad_y, target_grad_y)
        
        return loss_x + loss_y

class TotalLoss(nn.Module):
    def __init__(self, l1_weight=0.8, edge_weight=0.2):
        super(TotalLoss, self).__init__()
        self.l1_weight = l1_weight
        self.edge_weight = edge_weight
        self.l1_loss = nn.L1Loss()
        self.edge_loss = SobelEdgeLoss()

    def forward(self, pred, target):
        loss_l1 = self.l1_loss(pred, target)
        loss_edge = self.edge_loss(pred, target)
        
        total_loss = self.l1_weight * loss_l1 + self.edge_weight * loss_edge
        return total_loss
