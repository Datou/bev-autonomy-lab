# light_common.py — 灯色分类器的**唯一真源**（训练脚本与服务共用）。
#
# 为什么要单独一个文件：灯色是一个**独立于 BEV 网络**的小分类器，如果训练脚本与服务各写一份
# 网络结构，架构一分叉就是"训练照跑、上线全错、而且看不出来" —— 这正是 bev_common.py 存在的理由。
#
# 【v2：按**灯头**分类，3 类】red / amber / green。
#
# v1（已废弃）是"三个灯位各裁一张 + 4 类（含 off）"，让模型在**三次独立前向之间**比"哪一盏亮"——
# 那是跨图比较，结构上做不了：同一份数据单张 98%、灯头级只有 0.7359（26% 认错色，实测 549 组）。
# v2 一张窗口盖住整个灯头（世界尺度 1.6m 方格 -> 32x32），"哪盏亮"变成**图内比较**。
# 教训值得写进课程：模型不是瓶颈，**提问方式**才是。
import numpy as np
import torch
import torch.nn as nn

LIGHT_LABELS = ["red", "amber", "green"]
LIGHT_CROP = 32


class LightNet(nn.Module):
    """32x32 RGB light head -> red/amber/green, 32,451 parameters.
    Accuracy belongs to a checkpoint + asset distribution; see the corresponding acceptance report."""

    def __init__(self, nc=len(LIGHT_LABELS)):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
            nn.Flatten(), nn.Linear(192, nc),
        )

    def forward(self, x):
        return self.f(x)


def load_light(path, dev="cpu"):
    """返回 (net, ckpt)。net 处于 eval 模式。"""
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = LightNet(int(ck.get("ncls") or len(ck.get("labels") or LIGHT_LABELS))).to(dev).eval()
    net.load_state_dict(ck["state"])
    return net, ck


def crops_to_tensor(buf, count, crop=None):
    """wire 格式：count 张 crop*crop*3 的 RGB 字节（行优先、自上而下）。
    与采集页写的 crops.bin 同一口径 —— 采集端与推理端必须逐字一致，否则是静默的域差。
    crop 不传时**从字节数反解**（crop = sqrt(len/(3*count))），这样 24/32 两种口径都能接，
    不会因为换了裁剪尺寸就把服务打死；反解不出整数就报错，绝不猜一个尺寸硬跑。"""
    if crop is None:
        if count <= 0 or len(buf) % (3 * count):
            raise ValueError(f"crop 字节数 {len(buf)} 与 count={count} 不匹配")
        crop = int(round((len(buf) / (3 * count)) ** 0.5))
        if crop * crop * 3 * count != len(buf):
            raise ValueError(f"crop 尺寸反解失败：{len(buf)} / (3*{count}) 不是完全平方数")
    need = count * crop * crop * 3
    if len(buf) != need:
        raise ValueError(f"crop 字节数 {len(buf)} != {need}（count={count} crop={crop}）")
    a = np.frombuffer(buf, dtype=np.uint8).reshape(count, crop, crop, 3).astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def infer_lights(net, x, dev="cpu"):
    """-> (count, ncls) 的 float32 概率。ncls 取自 checkpoint（v2 = 3：红/黄/绿）。"""
    return net(x.to(dev)).softmax(1).cpu().numpy().astype(np.float32)
