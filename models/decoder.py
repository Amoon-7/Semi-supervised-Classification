# models/decoder.py
import torch.nn as nn

class BasicBlockDecoder(nn.Module):
    def __init__(self, in_channels, out_channels, upsample=False):
        super().__init__()
        self.upsample = upsample

        if upsample:
            self.up = nn.ConvTranspose2d(in_channels, out_channels,
                                         kernel_size=2, stride=2)
            self.conv1 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        else:
            self.up = nn.Identity()
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if upsample:
            self.skip = nn.ConvTranspose2d(in_channels, out_channels,kernel_size=2, stride=2)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.up(x)
        out = self.relu(self.bn1(self.conv1(out)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)


class DecoderResNet18(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()

        self.fc = nn.Linear(latent_dim,512*4*4)
        self.unflatten = nn.Unflatten(1,(512,4,4))

        # Reverse ResNet18 layers
        self.layer4 = nn.Sequential(
            BasicBlockDecoder(512, 256, upsample=True),   # 4->8
            BasicBlockDecoder(256, 256) )

        self.layer3 = nn.Sequential(
            BasicBlockDecoder(256, 128, upsample=True),   # 8->16
            BasicBlockDecoder(128, 128))

        self.layer2 = nn.Sequential(
            BasicBlockDecoder(128, 64, upsample=True),    # 16->32
            BasicBlockDecoder(64, 64))

        self.final_conv = nn.Conv2d(64, 3, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.fc(z)
        x = self.unflatten(x)                  # (512,4,4)

        x = self.layer4(x)                     # (256,8,8)
        x = self.layer3(x)                     # (128,16,16)
        x = self.layer2(x)                     # (64,32,32)
        x = self.final_conv(x)                 # (3,32,32)
        return x
