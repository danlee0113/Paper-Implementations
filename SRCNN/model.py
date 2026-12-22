from PIL import Image
from pathlib import Path
from dotenv import load_dotenv
import os

import cv2

import torch
import torch.nn as nn

load_dotenv()


"""
SRCNN is a 3-layer CNN.

- Architecture : Conv1 -> ReLU ->  Conv2 -> ReLU -> Conv3 
- Only uses Y channel.
- SGD
"""

class SRCNN(nn.Module):
    def __init__(self, input_mean=0.0):
        super().__init__()

        # 입력 평균 이동 (EDSR의 MeanShift와 같은 방식): forward에서 입력에서 빼고 출력에 다시 더함.
        # 0이면 기존 모델과 완전히 같음. state_dict에 저장되므로 평가 코드는 checkpoint만 불러오면 됨.
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
    
        self.conv1 = nn.Conv2d(in_channels = 1, out_channels = 64, kernel_size = 9, padding = 0, stride = 1)
        self.conv2 = nn.Conv2d(in_channels = 64, out_channels = 32, kernel_size = 1, padding = 0, stride = 1)
        self.conv3 = nn.Conv2d(in_channels = 32, out_channels = 1, kernel_size = 5, padding = 0, stride = 1)
        self.relu = nn.ReLU()

        self._init_weights()   # ← 레이어 정의 다음에 호출

    def _init_weights(self):
        # 논문: weight ~ Gaussian(mean=0, std=0.001), bias = 0
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.001)
                nn.init.zeros_(m.bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # input_mean이 없는 예전 checkpoint(v1~v7)는 input_mean = 0 으로 불러옴
        state_dict.setdefault(prefix + "input_mean", torch.tensor(0.0))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x):
        x = x - self.input_mean
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)

        return x + self.input_mean


    
