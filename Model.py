
import torch
import torch.nn as nn


# ============================================================
# CONVOLUTIONAL BLOCK
# ============================================================

class DoubleConv(nn.Module):
    """
    Two consecutive convolutional layers.
    Each convolution is followed by BatchNorm and ReLU.
    """

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# ============================================================
# U-NET
# ============================================================

class UNet(nn.Module):
    """
    U-Net for binary left ventricular segmentation.

    Input:
        [batch_size, 1, 112, 112]

    Output:
        [batch_size, 1, 112, 112]

    Output contains logits. Apply sigmoid when converting
    logits into segmentation probabilities.
    """

    def __init__(self, in_channels=1, out_channels=1):

        super().__init__()

        # Downsampling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.encoder1 = DoubleConv(in_channels, 32)
        self.encoder2 = DoubleConv(32, 64)
        self.encoder3 = DoubleConv(64, 128)
        self.encoder4 = DoubleConv(128, 256)

        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)

        # Upsampling
        self.upconv4 = nn.ConvTranspose2d(
            512, 256, kernel_size=2, stride=2
        )
        self.decoder4 = DoubleConv(512, 256)

        self.upconv3 = nn.ConvTranspose2d(
            256, 128, kernel_size=2, stride=2
        )
        self.decoder3 = DoubleConv(256, 128)

        self.upconv2 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.decoder2 = DoubleConv(128, 64)

        self.upconv1 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.decoder1 = DoubleConv(64, 32)

        # Final segmentation layer
        self.output_conv = nn.Conv2d(
            32, out_channels, kernel_size=1
        )

    def forward(self, x):

        # Encoder
        enc1 = self.encoder1(x)

        enc2 = self.encoder2(
            self.pool(enc1)
        )

        enc3 = self.encoder3(
            self.pool(enc2)
        )

        enc4 = self.encoder4(
            self.pool(enc3)
        )

        # Bottleneck
        bottleneck = self.bottleneck(
            self.pool(enc4)
        )

        # Decoder + skip connections
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.decoder1(dec1)

        return self.output_conv(dec1)
