#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""
ConvTranspose2D算子golden实现
以 torch 组合实现转置卷积（插零上采样 + 滑窗加权求和 + 偏置）的结果为 golden

接口顺序与 JSON 的 input_desc + attr_desc 完全一致：
    impl(x, w, b=None, stride=1, padding=0, output_padding=0, dilation=1)

本题约定：
    - groups = 1，输入输出均为 4 维 (N, C, H, W) 的连续 ND 张量；
    - x/w 支持 float16/float32 且一致；b 固定 float32，未提供时视为不加偏置；
    - 输出尺寸由 3.2 节公式（stride/padding/output_padding/dilation）联合决定；
    - 全部中间计算在 FLOAT32 中完成后 cast 回输入 dtype。
"""
import numpy as np
import torch
import torch.nn.functional as F


def _pair(value):
    """int / (int, int) 统一成 (h, w) 二元组"""
    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


def impl(x, w, b=None, stride=1, padding=0, output_padding=0, dilation=1):
    """ConvTranspose2D算子golden实现（groups = 1）

    参数名与顺序与 JSON 的 input_desc + attr_desc 一致：
        x: (N, C_in, H_in, W_in) numpy 数组或 torch.Tensor，输入张量
        w: (C_in, C_out, kH, kW) 转置卷积权重（与 x 同 dtype）
        b: (C_out,) 输出通道偏置（float32）或 None，默认 None（不叠加偏置）
        stride: int，输入元素在输出上的滑动步长（上采样倍率），默认 1
        padding: int，输出侧裁剪量，默认 0
        output_padding: int，输出末端额外零填充量，默认 0
        dilation: int，卷积核膨胀率，默认 1

    返回与输入同为 numpy 或同为 torch 的输出:
        y: (N, C_out, H_out, W_out)，dtype 与 x 一致
    """
    return_numpy = not isinstance(x, torch.Tensor)
    x_t = torch.as_tensor(x)            # numpy / torch 输入统一转 torch
    orig_dtype = x_t.dtype
    w_t = torch.as_tensor(w)

    # 统一 FLOAT32 计算（fp16 精度不足，内部用 FP32）；偏置固定 fp32
    x32 = x_t.float()
    w32 = w_t.float()
    b32 = None
    if b is not None:
        b_t = torch.as_tensor(b)
        if b_t.numel() > 0:
            b32 = b_t.float()

    # 转置卷积：等价于插零上采样后步长 1 滑窗加权求和，再按 padding 裁剪并叠偏置
    y = F.conv_transpose2d(
        x32, w32, b32,
        stride=_pair(stride), padding=_pair(padding),
        output_padding=_pair(output_padding), dilation=_pair(dilation),
    )

    # 转回原始 dtype（与 JSON output_desc 一致）
    y = y.to(orig_dtype)

    if return_numpy:
        return y.numpy()
    return y


if __name__ == "__main__":
    # 仅 1 个快速自检 case（小规模、不在 JSON 的 15 个用例中）：2×2 单位核手算核对
    x = np.array([[[[1.0, 2.0],
                    [3.0, 4.0]]]], dtype=np.float32)          # (1, 1, 2, 2)
    w = np.array([[[[1.0, 0.0],
                    [0.0, 1.0]]]], dtype=np.float32)          # (1, 1, 2, 2)
    b = np.array([10.0], dtype=np.float32)                    # (1,)

    y = impl(x, w, b, stride=1, padding=0, output_padding=0, dilation=1)
    expected = np.array([[[[11.0, 12.0, 10.0],
                           [13.0, 15.0, 12.0],
                           [10.0, 13.0, 14.0]]]], dtype=np.float32)
    assert y.shape == (1, 1, 3, 3) and y.dtype == np.float32
    np.testing.assert_allclose(y, expected, rtol=0, atol=1e-6)

    # torch 输入路径与 numpy 路径结果一致
    y_t = impl(torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(b), 1, 0, 0, 1)
    assert isinstance(y_t, torch.Tensor) and torch.allclose(y_t, torch.from_numpy(y))

    print(f"Self-check case: x=(1,1,2,2), w=(1,1,2,2), stride=1, bias=Y, "
          f"y={tuple(y.shape)}/{y.dtype}")
    print("All tests passed!")
