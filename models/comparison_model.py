"""FP32 view of the submitted two-resolution network; training weights are shared."""
import torch
from torch import nn
from advanced_model import AdvancedDetector


class ComparisonDetector(nn.Module):
    def __init__(self, detector, input_size=96):
        super().__init__()
        if input_size not in (96, 224):
            raise ValueError('input_size must be 96 or 224')
        self.detector = detector
        self.input_size = input_size

    def forward(self, x):
        return self.detector(x)


def load_comparison(checkpoint, input_size):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict']
    detector = AdvancedDetector().eval()
    if 'c1.0.bias' in state:
        detector = detector.fused()
    detector.load_state_dict(state)
    return ComparisonDetector(detector.eval(), input_size).eval()
