import sys
import os
from pathlib import Path

# 添加项目根目录到Python路径
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torch.nn as nn
from mmcv import Config
from mmdet3d.models import build_model

# 必须在加载config之前导入插件，以注册所有的模型
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.bevformer.detectors import BEVFormer

class VLAbBEVEncoder(nn.Module):
    def __init__(self, config_path="configs/bevformer/bevformer_base.py"):
        super().__init__()
        
        # 获取项目根目录
        project_root = Path(__file__).parent.parent
        
        # 使用绝对路径构建config和checkpoint路径
        if not Path(config_path).is_absolute():
            config_path = project_root / config_path
        
        # 加载bevfomer的config配置以及构建模型
        self.config = Config.fromfile(str(config_path))
        self.bevformer = build_model(self.config.model)
        
        # 在checkpoints中加载预训练权重
        checkpoint_path = project_root / "checkpoints" / "bevformer_r101_dcn_24ep.pth"
        
        if not checkpoint_path.exists():
            print(f"警告：检查点文件不存在：{checkpoint_path}")
            print("跳过权重加载")
        else:
            print(f"正在加载预训练权重：{checkpoint_path}...")
            checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
            
            # 检查checkpoint的结构
            print(f"Checkpoint keys: {checkpoint.keys()}")
            
            # 尝试加载模型权重（处理不同的checkpoint格式）
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                # 直接使用checkpoint作为state_dict
                state_dict = checkpoint
            
            self.bevformer.load_state_dict(state_dict, strict=False)
            print("预训练权重加载成功！")
        # 创建MLP层，将BEV特征映射到我们需要的维度
        self.bev_dim = 256
        self.embedding_dim = 4096
        self.vla_projector = nn.Sequential(
            nn.Linear(self.bev_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, self.embedding_dim)
        )
    def forward(self, images,img_metas):
        """
        前向传播函数：输入6个环视相机图像，输出BEV特征的嵌入表示
        :param images: List[Tensor]，长度为6，每个元素是一个相机的图像张量，形状为 (B, C, H, W)
        :return: Tensor，形状为 (B, embedding_dim)，BEV特征的嵌入表示
        """
        # 1. 将6个相机的图像输入BEVFormer的backbone层
        mlvl_feats = self.bevformer.extract_feat(images)
        # 2 经过backbone后再经过bevformer的主网络
        bev_feat = self.bevformer.pts_bbox_head(mlvl_feats, img_metas, prev_bev=None,  only_bev=True)
        # 3. 将BEV特征通过MLP层映射到我们需要的维度
        bev_embedding = self.vla_projector(bev_feat)
        return bev_embedding,bev_feat



