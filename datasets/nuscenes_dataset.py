import os
import torch
from torch.utils.data import Dataset
# 需要提前安装: pip install nuscenes-devkit
from nuscenes.nuscenes import NuScenes
import numpy as np
from pyquaternion import Quaternion 

class VLADriveDataset(Dataset):
    def __init__(self, dataroot, version='v1.0-mini'):
        """
        初始化端到端 VLA 自动驾驶数据集
        :param dataroot: nuScenes 数据集的本地路径
        :param version: 使用的版本，默认用 mini 版快速跑通
        """
        super().__init__()
        self.dataroot = dataroot
        # 加载 nuScenes 核心 API
        print(f"正在加载 nuScenes {version} 数据集...")
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
        
        # 获取所有关键帧 (Samples)
        self.samples = self.nusc.sample
        print(f"成功加载，共找到 {len(self.samples)} 个关键帧样本！")

        # 自动驾驶的 6 个标准环视相机视角
        self.camera_types = [
            'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        核心逻辑：根据索引提取 VLA 模型需要的多模态数据
        """
        sample = self.samples[idx]
        
        # 1. 提取视觉部分 (Vision): 获取 6 个相机的图像路径
        image_paths = []
        camera_intrinsics = []
        camera2ego_rots = []
        camera2ego_trans = []
        
        for cam in self.camera_types:
            cam_data_token = sample['data'][cam]
            cam_data = self.nusc.get('sample_data', cam_data_token)
            # 获取绝对路径
            img_path = os.path.join(self.dataroot, cam_data['filename'])
            image_paths.append(img_path)
            
            # 获取摄像头标定参数（使用 'calibrated_sensor' 而不是 'calibrated_sensor_data'）
            cam_intrinsic = self.nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
            camera_intrinsics.append(np.array(cam_intrinsic['camera_intrinsic'], dtype=np.float32))
            camera2ego_rots.append(np.array(Quaternion(cam_intrinsic['rotation']).rotation_matrix, dtype=np.float32))
            camera2ego_trans.append(np.array(cam_intrinsic['translation'], dtype=np.float32))

        # 2. 提取语言部分 (Language): 构造 Prompt
        # 在实际项目中，我们可以根据自车的当前速度或规划动作，动态生成 Prompt
        instruction_prompt = (
            "You are an autonomous driving agent. "
            "Based on the 6 surround-view cameras, predict the future waypoints for the next 3 seconds."
        )

        # 3. 提取动作部分 (Action): 获取未来轨迹 (Ground Truth)
        # TODO: 这里需要利用 nuScenes 提供的 ego_pose 矩阵进行坐标系转换，
        # 将未来的 x, y 坐标转换到当前自车坐标系下。我们下一步专门写这块数学逻辑。
        dummy_waypoints = torch.zeros((6, 2)) # 占位符：假设预测未来 6 个点，每个点有 (x, y)
        # 3. 提取动作部分 (Action): 获取未来 6 个关键帧 (约 3 秒) 的真实轨迹
        waypoints = []
        curr_sample = sample
        
        # 3.1 获取自车当前的全局位姿 (以 CAM_FRONT 的时间戳为基准)
        cam_front_data = self.nusc.get('sample_data', curr_sample['data']['CAM_FRONT'])
        curr_ego_pose = self.nusc.get('ego_pose', cam_front_data['ego_pose_token'])
        curr_trans = np.array(curr_ego_pose['translation'])
        curr_rot = Quaternion(curr_ego_pose['rotation'])
        
        # 3.2 往未来遍历 6 个关键帧
        for _ in range(6):
            # 如果到了场景尽头，没有下一帧了，就跳出
            if curr_sample['next'] == '':
                break
            # 获取下一帧
            curr_sample = self.nusc.get('sample', curr_sample['next'])
            
            # 获取下一帧的全局位姿
            future_cam_data = self.nusc.get('sample_data', curr_sample['data']['CAM_FRONT'])
            future_ego_pose = self.nusc.get('ego_pose', future_cam_data['ego_pose_token'])
            future_trans = np.array(future_ego_pose['translation'])
            
            # 3.3 核心数学：全局坐标系转自车局部坐标系
            # 向量相减求出平移偏移量
            offset = future_trans - curr_trans
            # 用当前旋转四元数的逆矩阵，将偏移量旋转到自车视角
            local_offset = curr_rot.inverse.rotate(offset)
            
            # 自动驾驶主要关注二维平面的行驶轨迹：x(前进方向), y(左右方向)
            waypoints.append([local_offset[0], local_offset[1]])
            
        # 3.4 边界处理：如果未来帧不够 6 个（比如在视频最后），用最后一个点补齐
        while len(waypoints) < 6:
            if len(waypoints) > 0:
                waypoints.append(waypoints[-1])
            else:
                waypoints.append([0.0, 0.0])
                
        # 转换为 PyTorch Tensor (Shape: 6, 2)
        gt_waypoints = torch.tensor(waypoints, dtype=torch.float32)

        # ====== 下方的 return 需要把 dummy_waypoints 改成 gt_waypoints ======
        return {
            "image_paths": image_paths,       
            "instruction": instruction_prompt,
            "waypoints": gt_waypoints,         # 替换这里！
            "img_metas": {
                "camera_intrinsics": np.array(camera_intrinsics, dtype=np.float32),
                "camera2ego_rots": np.array(camera2ego_rots, dtype=np.float32),
                "camera2ego_trans": np.array(camera2ego_trans, dtype=np.float32),
            }
        }

# ================= 测试代码 =================
if __name__ == "__main__":
    # 确保这里的路径和你实际解压的路径一致
    dummy_dataroot = "./data/nuscenes-mini" 
    
    dataset = VLADriveDataset(dataroot=dummy_dataroot)
    
    # 打印第一帧数据看看长什么样
    sample_data = dataset[0]
    print("\n--- 成功提取单帧数据 ---")
    print("指令 Prompt:", sample_data['instruction'])
    print("包含的图像数量:", len(sample_data['image_paths']))
    print("第一张图像路径:", sample_data['image_paths'][0])
    print("未来3秒轨迹 (x向前, y向左):\n", sample_data['waypoints'])