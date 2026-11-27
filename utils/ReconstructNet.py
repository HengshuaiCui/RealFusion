import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors
from torch.nn import init, Sequential
import numpy as np
import kornia

class BasicConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, activation=None, use_bn=False):
        super(BasicConv, self).__init__()
        self.use_bn = use_bn
        self.activation = activation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2)
        self.conv.weight.data.normal_(0, 0.01)
        self.conv.bias.data.zero_()
        self.bn = nn.BatchNorm2d(out_channels)
        self.bn.weight.data.fill_(1)
        self.bn.bias.data.zero_()

    def forward(self, input):
        input = self.conv(input)
        if self.use_bn:
            input = self.bn(input)
        if self.activation:
            input = self.activation(input)

        return input



class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        base_channel = 32
        self.avgpool = nn.AvgPool2d((2, 2))
        self.conv1_1_2 = BasicConv(1, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv1_2_2 = BasicConv(base_channel, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)

        self.conv2_1_2 = BasicConv(base_channel, base_channel * 2, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv2_2_2 = BasicConv(base_channel * 2, base_channel * 2, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)

        self.conv3_1_2 = BasicConv(base_channel * 2, base_channel * 4, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv3_2_2 = BasicConv(base_channel * 4, base_channel * 4, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv3_3_2 = BasicConv(base_channel * 4, base_channel * 4, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)


    def forward(self, x):
        x = self.conv1_1_2(x)
        x = self.conv1_2_2(x)
        s1 = x
        x = self.avgpool(x)
        x = self.conv2_1_2(x)
        x = self.conv2_2_2(x)
        s2 = x
        x = self.avgpool(x)
        x = self.conv3_1_2(x)
        x = self.conv3_2_2(x)
        x = self.conv3_3_2(x)
        s3 = x

        return s1, s2, s3

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        base_channel = 32
        self.maxpool = nn.MaxPool2d(2, 2)
        self.conv1_2 = BasicConv(base_channel * 4, base_channel * 2, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv2_2 = BasicConv(base_channel * 2, base_channel * 2, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)

        self.conv3_2 = BasicConv(base_channel * 4, base_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv4_2 = BasicConv(base_channel, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)

        self.conv5_2 = BasicConv(base_channel * 2, base_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv6_2 = BasicConv(base_channel, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv_out = BasicConv(base_channel, 1, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=False)
     
    def forward(self, s1, s2, s3):
        de = []
        x = s3
        x = self.conv1_2(x)
        x = self.conv2_2(x)
        de.append(x)

        x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x = torch.cat([x, s2], 1)
        x = self.conv3_2(x)
        x = self.conv4_2(x)
        de.append(x)

        x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        x = torch.cat([x, s1], 1)
        x = self.conv5_2(x)
        x = self.conv6_2(x)
        de.append(x)

        x = self.conv_out(x)

        return x, de

class ReconstructNet(nn.Module):
    def __init__(self):
        super(ReconstructNet, self).__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
    def forward(self, input_1):
        s1, s2, s3 = self.encoder(input_1)
        res, de = self.decoder(s1, s2, s3)
        en = [s1, s2, s3]
        return res, en, de



