"""Heatmap keypoint head: token grid -> 2x deconv (x4 upsampling) -> K heatmaps."""
import torch.nn as nn


class HeatmapHead(nn.Module):
    def __init__(self, in_channels=384, num_keypoints=17, deconv_channels=256, num_deconv=2):
        super().__init__()
        layers, c = [], in_channels
        for _ in range(num_deconv):
            layers += [nn.ConvTranspose2d(c, deconv_channels, 4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(deconv_channels), nn.ReLU(inplace=True)]
            c = deconv_channels
        self.deconv = nn.Sequential(*layers)
        self.final = nn.Conv2d(c, num_keypoints, 1)
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, std=0.001)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        nn.init.normal_(self.final.weight, std=0.001)
        nn.init.zeros_(self.final.bias)

    def forward(self, fmap):
        return self.final(self.deconv(fmap))
