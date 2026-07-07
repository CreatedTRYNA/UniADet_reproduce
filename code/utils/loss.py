import numpy as np
import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """
    Focal loss implementation adapted from common PyTorch implementations.

    The training scripts use alpha=0.25, gamma=2.0, balance_index=1,
    smooth=1e-5 for binary anomaly segmentation.
    """

    def __init__(self, apply_nonlin=None, alpha=None, gamma=2, balance_index=0, smooth=1e-5, size_average=True):
        super().__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average
        if self.smooth is not None and not (0 <= self.smooth <= 1.0):
            raise ValueError("smooth value should be in [0, 1]")

    def forward(self, logit, target):
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)
        num_class = logit.shape[1]

        if logit.dim() > 2:
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))

        target = torch.squeeze(target, 1).view(-1, 1)
        alpha = self.alpha
        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_class
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
        elif isinstance(alpha, float):
            alpha = torch.ones(num_class, 1) * (1 - self.alpha)
            alpha[self.balance_index] = self.alpha
        else:
            raise TypeError("Unsupported alpha type")

        if alpha.device != logit.device:
            alpha = alpha.to(logit.device)

        idx = target.cpu().long()
        one_hot_key = torch.zeros(target.size(0), num_class, device=logit.device)
        one_hot_key = one_hot_key.scatter_(1, idx.to(logit.device), 1)
        if self.smooth:
            one_hot_key = torch.clamp(one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth)

        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()
        alpha = torch.squeeze(alpha[idx])
        loss = -1 * alpha * torch.pow((1 - pt), self.gamma) * logpt
        return loss.mean() if self.size_average else loss


class BinaryDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, targets):
        batch_size = targets.size(0)
        smooth = 1
        input_flat = input.view(batch_size, -1)
        targets_flat = targets.view(batch_size, -1)
        intersection = input_flat * targets_flat
        dice = (2 * intersection.sum(1) + smooth) / (input_flat.sum(1) + targets_flat.sum(1) + smooth)
        return 1 - dice.sum() / batch_size
