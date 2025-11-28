import os
from pathlib import Path

import cv2
import torch

from torch.utils.data import DataLoader

from preprocess_dataset.transforms import \
    Compose, ToPILImage, ToTensor, Resize, RandomHorizontalFlip, RandomVerticalFlip, RandomAffine, Normalize


def cv2_loader_lung(path, is_mask):
    if is_mask:
        img = cv2.imread(path)
        img[img > 0] = 1
    else:
        img = cv2.imread(path)

    return img

# 增强的数据增强配置，大幅提升模型泛化能力和分割精度
def get_lung_transform(image_resize):
    transform_train = Compose([
        ToPILImage(),
        Resize((image_resize, image_resize)),
        # 添加水平和垂直翻转，提高模型对不同方向的鲁棒性
        RandomHorizontalFlip(p=0.5),
        RandomVerticalFlip(p=0.5),
        # 增强的仿射变换：旋转角度扩大，缩放范围扩大
        # 这对医学图像分割非常重要，可以模拟不同的拍摄角度和缩放
        RandomAffine(degrees=30, scale=(0.8, 1.3), translate=(0.1, 0.1)),
        ToTensor(),
        Normalize(mean=[0.0, 0.0, 0.0], std=[1., 1., 1.]),
    ])
    transform_test = Compose([
        ToPILImage(),
        Resize((image_resize, image_resize)),
        ToTensor(),
        Normalize(mean=[0.0, 0.0, 0.0], std=[1., 1., 1.]),
    ])
    return transform_train, transform_test


class LungDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform=None, target_transform=None, train=False, loader=cv2_loader_lung,
                 image_size: int = 0, fold: int = 0):
        self.root = root
        self.imgs_root = os.path.join(f"{self.root}/images/")
        self.masks_root = os.path.join(f"{self.root}/masks/")
        self.fold = fold
        
        # 获取所有图像和掩码文件
        img_files = sorted([f for f in os.listdir(self.imgs_root) if f.endswith('.png')])
        mask_files = sorted([f for f in os.listdir(self.masks_root) if f.endswith('.png')])
        
        # 确保图像和掩码匹配
        common_files = sorted(set(img_files) & set(mask_files))
        print(f"找到 {len(common_files)} 对匹配的图像和掩码")
        
        # 按照3:1划分训练集和测试集
        total_num = len(common_files)
        train_num = int(total_num * 0.75)  # 75% 用于训练
        
        self.training_files = common_files[:train_num]
        self.testing_files = common_files[train_num:]
        
        # 如果有fold参数，可以进行交叉验证（可选）
        if self.fold != 0:
            print(f"注意: COVID-19数据集使用固定的3:1划分，fold参数仅用于兼容性")

        self.paths = sorted(common_files)
        self.image_size = image_size
        self.transform = transform
        self.loader = loader
        self.train = train
        self.target_transform = target_transform

        # print('num of data:{}'.format(len(self.paths)))
        print('训练集数量:{}'.format(len(self.training_files)))
        print('测试集数量:{}'.format(len(self.testing_files)))

    def __getitem__(self, index):

        if self.train:
            filename = self.training_files[index]
            img = self.loader(os.path.join(self.imgs_root, filename), is_mask=False)
            mask = self.loader(os.path.join(self.masks_root, filename), is_mask=True)
        else:
            filename = self.testing_files[index]
            img = self.loader(os.path.join(self.imgs_root, filename), is_mask=False)
            mask = self.loader(os.path.join(self.masks_root, filename), is_mask=True)

        img, mask = self.transform(img, mask)
        img = (img.mean(dim=0).unsqueeze(0) / 255.0) * 2 - 1
        out_dict = {"conditioned_image": img}
        mask = mask.mean(2)
        mask = 2 * -mask + 1.0

        return mask.unsqueeze(0), out_dict, f"{Path(filename).stem}_{index}"

    def __len__(self):
        if self.train:
            return len(self.training_files)
        else:
            return len(self.testing_files)
