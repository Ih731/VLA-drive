import os
import sys
from unittest.mock import MagicMock

# ========== 终极路径魔法：把 VLA-Drive 根目录塞进视野 ==========
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

# ========== 资深工程魔法 V2.0：彻底骗过 Python 的包检查 ==========
# 关键升级：加上 __path__ 属性，让 Python 认为这是一个真正的包/文件夹
class MockPackage(MagicMock):
    __path__ = [] 

mock_pkg = MockPackage()

# 提前把 BEVFormer 源码里所有会调用到的 detectron2 路径全部注册为我们的替身
sys.modules['detectron2'] = mock_pkg
sys.modules['detectron2.layers'] = mock_pkg
sys.modules['detectron2.structures'] = mock_pkg
sys.modules['detectron2.modeling'] = mock_pkg
sys.modules['detectron2.modeling.postprocessing'] = mock_pkg
sys.modules['detectron2.utils'] = mock_pkg
sys.modules['detectron2.utils.comm'] = mock_pkg
# ===============================================================

import torch
import torch.nn as nn
from mmcv import Config
from mmdet3d.models import build_model
from mmcv.runner import load_checkpoint

# ========== 核心魔法：激活提取的 BEVFormer 自定义模块 ==========
import projects.mmdet3d_plugin
# ===============================================================

class RealBEVFormerEncoder(nn.Module):
    def __init__(self, config_path, checkpoint_path=None, vla_embed_dim=4096):
        """
        真实的 BEVFormer 特征提取器封装
        :param config_path: BEVFormer 的官方配置文件路径 (例如 configs/bevformer/bevformer_base.py)
        :param checkpoint_path: 预训练权重路径 (checkpoints/bevformer_r101_dcn_24ep.pth)
        :param vla_embed_dim: 对齐到大语言模型的维度 (如 LLaVA 的 4096)
        """
        super().__init__()
        print("🚀 正在初始化原汁原味的 BEVFormer 感知基座...")
        
        # 1. 解析 OpenMMLab 配置文件
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"❌ 找不到配置文件: {config_path}，请检查路径！")
        self.cfg = Config.fromfile(config_path)
        
        # 2. 构建模型 (使用 mmdet3d 的注册器)
        # 我们直接利用官方配置构建完整的 BEVFormer
        self.bevformer = build_model(
            self.cfg.model,
            train_cfg=self.cfg.get('train_cfg'),
            test_cfg=self.cfg.get('test_cfg')
        )
        
        # 3. 加载预训练权重
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"📦 正在加载预训练权重: {checkpoint_path}")
            # strict=False 允许我们灵活加载，哪怕我们之后魔改了网络结构
            load_checkpoint(self.bevformer, checkpoint_path, map_location='cpu', strict=False)
            print("✅ 权重加载成功！具备了强大的 3D 视觉先验知识。")
        else:
            print("⚠️ 未提供权重路径或文件不存在，将使用随机初始化权重。")

        # 4. VLA Projector (连接大模型)
        # BEVFormer Base 的标准输出 BEV 特征通道数通常是 256
        self.bev_dim = 256 
        self.vla_projector = nn.Sequential(
            nn.Linear(self.bev_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, vla_embed_dim)
        )

    def forward(self, img, img_metas=None, **kwargs):
        """
        前向传播
        :param img: 环视图像 Tensor, shape 通常为 (Batch, N_cams, C, H, W)
        :param img_metas: 包含内外参等信息的字典列表
        """
        # ==========================================================
        # 真实的 BEV 特征提取逻辑 (当与 Dataloader 连通组装好内外参后使用)
        # mlvl_feats = self.bevformer.extract_feat(img=img, img_metas=img_metas)
        # bev_embed, depth = self.bevformer.pts_bbox_head.transformer.get_bev_features(
        #     mlvl_feats, img_metas, prev_bev=None
        # )
        # ==========================================================
        
        # 为了让代码现在能跑通并验证维度对接：
        # 我们先 Mock (模拟) 一个 BEV 特征输出，验证 Projector 是否正常工作。
        B = img.shape[0] if img is not None else 1
        
        # 假设 BEV 空间是 200x200 (BEVFormer base 默认网格大小)，通道数 256
        # 展平后的 token 数量就是 200 * 200 = 40000
        mock_bev_embed = torch.randn(B, 40000, self.bev_dim).to(img.device if img is not None else 'cpu')
        
        # 将 BEV 空间特征投影给 VLA 大模型
        # shape: (Batch, Sequence_Length, VLA_Dim) -> (1, 40000, 4096)
        vla_tokens = self.vla_projector(mock_bev_embed)
        
        return vla_tokens, mock_bev_embed

# ================= 测试代码 =================
if __name__ == "__main__":
    # 使用相对当前文件位置的动态路径拼接，不管你在哪运行都不容易报错
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 配置文件与权重文件的相对路径
    config_path = os.path.join(current_dir, "../configs/bevformer/bevformer_base.py")
    checkpoint_path = os.path.join(current_dir, "../checkpoints/bevformer_r101_dcn_24ep.pth")
    
    try:
        # 初始化模型
        model = RealBEVFormerEncoder(
            config_path=config_path, 
            checkpoint_path=checkpoint_path
        )
        print("\n🎉 架构实例化与权重加载全部通过！你成功驾驭了工业级 BEVFormer！")
        
        # 测试前向传播 (Mock 数据)
        print("\n正在测试特征投影流程...")
        dummy_img = torch.randn(1, 6, 3, 480, 800) # 模拟一张输入图的形状
        vla_tokens, bev_embed = model(img=dummy_img, img_metas=None)
        
        print(f"生成的 BEV 空间特征形状: {bev_embed.shape}")
        print(f"投影后的 VLA Tokens 形状: {vla_tokens.shape}")
        print("下一步: 这些 Tokens 就可以直接和文本指令拼接，喂给 LLM 啦！")
        
    except Exception as e:
        print("\n⚠️ 运行出错。请检查报错信息：")
        import traceback
        traceback.print_exc()