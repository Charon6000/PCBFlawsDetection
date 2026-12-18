import torch.nn as nn

# Linear fuinction with Kaiming He inicialization
class KaimingLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias = True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias, device, dtype)
        nn.init.kaiming_uniform_(self.weight, mode="fan_in", nonlinearity="linear")
        if self.bias is not None:
            nn.init.zeros_(self.bias)
