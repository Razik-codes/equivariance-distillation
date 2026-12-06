"""Models from docs/protocol.md section 3."""

import torch
from escnn import gspaces, nn as enn

TEACHER_G_FIELDS = (16, 32, 64, 128)
POOL_AFTER_BLOCKS = (2, 3)
NUM_CLASSES = 10
STUDENT_WIDTHS = (32, 64, 128, 256)
DROPOUT = 0.5


def _block(in_type, n_fields):
    gspace = in_type.gspace
    out_type = enn.FieldType(gspace, n_fields * [gspace.regular_repr])
    return enn.SequentialModule(
        enn.R2Conv(in_type, out_type, kernel_size=3, padding=1, bias=False),
        enn.InnerBatchNorm(out_type),
        enn.ReLU(out_type),
    )


class TeacherG(torch.nn.Module):
    """C8 G-CNN whose logits are invariant to 90-degree rotations of the input.

    All TeacherG instances in a process must use the same device, because escnn shares
    basis tensors between instances.
    """

    def __init__(self):
        super().__init__()
        gspace = gspaces.rot2dOnR2(N=8)
        self.input_type = enn.FieldType(gspace, [gspace.trivial_repr])

        layers = []
        field_type = self.input_type
        for block_number, n_fields in enumerate(TEACHER_G_FIELDS, start=1):
            block = _block(field_type, n_fields)
            layers.append(block)
            field_type = block.out_type
            if block_number in POOL_AFTER_BLOCKS:
                layers.append(enn.PointwiseMaxPool(field_type, kernel_size=2))
        layers.append(enn.GroupPooling(field_type))

        self.features = enn.SequentialModule(*layers)
        self.classifier = torch.nn.Linear(TEACHER_G_FIELDS[-1], NUM_CLASSES)

    def forward(self, x):
        features = self.features(enn.GeometricTensor(x, self.input_type)).tensor
        return self.classifier(features.mean(dim=(2, 3)))


def _conv_block(in_channels, out_channels):
    return torch.nn.Sequential(
        torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        torch.nn.BatchNorm2d(out_channels),
        torch.nn.ReLU(),
    )


class StandardCNN(torch.nn.Module):
    """Plain CNN shared by the student S and teacher N; only the widths differ."""

    def __init__(self, widths):
        super().__init__()
        layers = []
        in_channels = 1
        for block_number, out_channels in enumerate(widths, start=1):
            layers.append(_conv_block(in_channels, out_channels))
            in_channels = out_channels
            if block_number in POOL_AFTER_BLOCKS:
                layers.append(torch.nn.MaxPool2d(kernel_size=2))

        self.features = torch.nn.Sequential(*layers)
        self.dropout = torch.nn.Dropout(DROPOUT)
        self.classifier = torch.nn.Linear(widths[-1], NUM_CLASSES)

    def forward(self, x):
        features = self.features(x).mean(dim=(2, 3))
        return self.classifier(self.dropout(features))


def student():
    return StandardCNN(STUDENT_WIDTHS)


def teacher_n(width=1.0):
    """Student architecture with every channel count multiplied by ``width``."""
    return StandardCNN(tuple(round(width * channels) for channels in STUDENT_WIDTHS))


MODEL_NAMES = ("student", "teacher_g", "teacher_n")


def build(name, width=1.0):
    if name == "teacher_n":
        return teacher_n(width)
    if width != 1.0:
        raise ValueError(f"only teacher_n has a width; got width={width} for {name!r}")
    if name == "student":
        return student()
    if name == "teacher_g":
        return TeacherG()
    raise ValueError(f"unknown model {name!r}; choose from {list(MODEL_NAMES)}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
