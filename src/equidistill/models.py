"""Models from docs/protocol.md section 3."""

import torch
from escnn import gspaces, nn as enn

TEACHER_G_FIELDS = (16, 32, 64, 128)
POOL_AFTER_BLOCKS = (2, 3)
NUM_CLASSES = 10


def _block(in_type, n_fields):
    gspace = in_type.gspace
    out_type = enn.FieldType(gspace, n_fields * [gspace.regular_repr])
    return enn.SequentialModule(
        enn.R2Conv(in_type, out_type, kernel_size=3, padding=1),
        enn.InnerBatchNorm(out_type),
        enn.ReLU(out_type),
    )


class TeacherG(torch.nn.Module):
    """C8 G-CNN whose logits are invariant to 90-degree rotations of the input."""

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


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
