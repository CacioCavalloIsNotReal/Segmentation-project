import torch

def dice_coef(y_true, y_pred):
    y_true_f = y_true.reshape(-1).float()
    y_pred_f = y_pred.reshape(-1).float()
    intersection = torch.sum(2.0 * y_true_f * y_pred_f)
    smooth = 1e-4
    return (intersection + smooth) / (torch.sum(y_true_f) + torch.sum(y_pred_f) + smooth)

def dice_coef_multilabel(y_true, y_pred, numLabels=7):
    dice = 0
    for index in range(numLabels):
        dice += dice_coef(y_true[:, index, :, :], y_pred[:, index, :, :])
    return dice / numLabels

def dice_loss(y_true, y_pred, numLabels=7):
    return 1 - dice_coef_multilabel(y_true, y_pred, numLabels)