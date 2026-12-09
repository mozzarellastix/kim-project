"""Explicit shared optimization policy for the opt-in controlled comparison."""
import torch


def learning_rate_factor(epoch, epochs):
    return max(1 - epoch / epochs, 0) * .99 + .01


def make_optimizer(model, learning_rate=.001, weight_decay=.01):
    decay, no_decay = [], []
    norms = tuple(cls for name, cls in vars(torch.nn).items()
                  if 'Norm' in name and isinstance(cls, type))
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            (no_decay if name == 'bias' or isinstance(module, norms) else decay).append(parameter)
    return torch.optim.AdamW([
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=learning_rate, betas=(.9, .999), eps=1e-8)


def yolo_options(batch_size):
    return dict(
        pretrained=False, optimizer='AdamW', lr0=.001, lrf=.01,
        momentum=.9, weight_decay=.01, nbs=batch_size,
        warmup_epochs=0.0, cos_lr=False, patience=0, amp=False,
        fliplr=.5, flipud=.5, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
        mosaic=0.0, close_mosaic=0, mixup=0.0, cutmix=0.0,
        copy_paste=0.0, erasing=0.0, auto_augment=None,
        multi_scale=0.0, deterministic=True, plots=False,
    )
