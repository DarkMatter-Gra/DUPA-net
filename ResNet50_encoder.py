# import torch
# import torch.nn as nn
# import torchvision.models as models

# # 使用方法：在前面导入该模块：from ResNet50_encoder import ResNet50Encoder
# # 然后在下面的代码中创建一个ResNet50Encoder对象（原实例化替换为encoder = ResNet50Encoder()）这个步骤

# class ResNet50Encoder(nn.Module):
#     def __init__(self, args, pretrained=True):
#         """
#         ResNet50-based encoder for feature extraction in diffusion GAN.
        
#         Args:
#             args: Argument object containing model configuration
#             pretrained (bool): Whether to use ImageNet pretrained weights
#         """
#         super(ResNet50Encoder, self).__init__()
        
#         self.num_channels = args.num_channels
#         self.nz = args.nz
#         self.image_size = args.image_size
        
#         # Load ResNet50 with or without pretrained weights
#         resnet = models.resnet50(pretrained=pretrained)
        
#         # Modify first convolution layer to handle custom number of input channels
#         self.conv1 = nn.Conv2d(
#             self.num_channels,
#             64,
#             kernel_size=7,
#             stride=2,
#             padding=3,
#             bias=False
#         )
        
#         # Initialize weights for modified conv1 if not pretrained
#         if not pretrained:
#             nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        
#         # Use ResNet50 layers (excluding the first conv layer and final fc layer)
#         self.bn1 = resnet.bn1
#         self.relu = resnet.relu
#         self.maxpool = resnet.maxpool
        
#         self.layer1 = resnet.layer1
#         self.layer2 = resnet.layer2
#         self.layer3 = resnet.layer3
#         self.layer4 = resnet.layer4
        
#         # Global average pooling
#         self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
#         # Calculate the feature dimension after ResNet50
#         resnet_fc_in_features = resnet.fc.in_features  # Typically 2048 for ResNet50
        
#         # Projection layers to match desired latent dimension (nz)
#         self.fc_mu = nn.Linear(resnet_fc_in_features, self.nz)
#         self.fc_logvar = nn.Linear(resnet_fc_in_features, self.nz)
        
#         # Initialize projection layers
#         nn.init.xavier_normal_(self.fc_mu.weight)
#         nn.init.xavier_normal_(self.fc_logvar.weight)
#         nn.init.zeros_(self.fc_mu.bias)
#         nn.init.zeros_(self.fc_logvar.bias)
        
#     def forward(self, x):
#         """
#         Forward pass through ResNet50 encoder.
        
#         Args:
#             x: Input tensor of shape (batch_size, num_channels, image_size, image_size)
            
#         Returns:
#             mu: Mean of latent distribution
#             logvar: Log variance of latent distribution
#         """
#         # Initial convolution and batch norm
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         x = self.maxpool(x)
        
#         # ResNet50 residual layers
#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.layer4(x)
        
#         # Global average pooling
#         x = self.avgpool(x)
#         x = torch.flatten(x, 1)
        
#         # Project to latent space
#         mu = self.fc_mu(x)
#         logvar = self.fc_logvar(x)
        
#         return mu, logvar

#     def get_features(self, x):
#         """
#         Extract intermediate features from ResNet50 layers.
        
#         Args:
#             x: Input tensor
            
#         Returns:
#             List of feature maps from different ResNet layers
#         """
#         features = []
        
#         x = self.conv1(x)
#         x = self.bn1(x)
#         x = self.relu(x)
#         features.append(x)
        
#         x = self.maxpool(x)
#         x = self.layer1(x)
#         features.append(x)
        
#         x = self.layer2(x)
#         features.append(x)
        
#         x = self.layer3(x)
#         features.append(x)
        
#         x = self.layer4(x)
#         features.append(x)
        
#         return features


import torch
import torch.nn as nn
import torchvision.models as models
from torch.cuda.amp import autocast

class ResNet50Encoder(nn.Module):
    def __init__(self, args, pretrained=True, freeze_layers=None):
        """
        基于 ResNet50 的编码器，用于特征提取，适用于扩散 GAN 或类似模型。

        参数:
            args: 包含以下属性的对象:
                - num_channels (int): 输入通道数（如 RGB 为 3，灰度为 1）。
                - nz (int): 潜在空间维度。
                - image_size (int): 输入图像尺寸（假定为正方形）。
            pretrained (bool): 是否使用 ImageNet 预训练权重。
            freeze_layers (list): 要冻结的层名称列表（如 ['layer1', 'layer2']）。
        """
        super(ResNet50Encoder, self).__init__()

        # 验证 args 参数
        required_args = ['num_channels', 'nz', 'image_size']
        for arg in required_args:
            if not hasattr(args, arg):
                raise ValueError(f"args 必须包含属性 '{arg}'")

        self.num_channels = args.num_channels
        self.nz = args.nz
        self.image_size = args.image_size

        # 加载 ResNet50 模型
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = models.resnet50(weights=weights)

        # 修改第一个卷积层以支持自定义通道数
        self.conv1 = nn.Conv2d(
            self.num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained:
            pretrained_weights = resnet.conv1.weight.clone()
            with torch.no_grad():
                if self.num_channels == 1:
                    # 对于单通道输入，将 3 通道权重求和
                    self.conv1.weight[:, 0, :, :] = pretrained_weights.sum(dim=1)
                elif self.num_channels >= 3:
                    # 复制前 3 个通道的预训练权重
                    self.conv1.weight[:, :3, :, :] = pretrained_weights
                    # 为额外通道初始化（若 num_channels > 3）
                    if self.num_channels > 3:
                        self.conv1.weight[:, 3:, :, :] = pretrained_weights.mean(dim=1, keepdim=True)
        else:
            nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')

        # 使用 ResNet50 的其他层
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # 冻结指定的层（包括批归一化层）
        if pretrained and freeze_layers:
            for layer_name in freeze_layers:
                layer = getattr(self, layer_name, None)
                if layer:
                    for param in layer.parameters():
                        param.requires_grad = False

        # 冻结批归一化层的参数和统计数据
        if pretrained:
            self.bn1.eval()
            for module in [self.layer1, self.layer2, self.layer3, self.layer4]:
                module.eval()

        # 添加 Dropout 层以正则化（仅在非return_features模式使用）
        self.dropout = nn.Dropout(p=0.5)

        # 投影层到潜在空间（仅在非return_features模式使用）
        resnet_fc_in_features = resnet.fc.in_features  # 通常为 2048
        self.fc_mu = nn.Linear(resnet_fc_in_features, self.nz)
        self.fc_logvar = nn.Linear(resnet_fc_in_features, self.nz)

        # 初始化投影层权重
        nn.init.xavier_normal_(self.fc_mu.weight)
        nn.init.xavier_normal_(self.fc_logvar.weight)
        nn.init.zeros_(self.fc_mu.bias)
        nn.init.zeros_(self.fc_logvar.bias)
        
        # 如果只使用return_features模式，冻结这些不会被使用的层
        # 这可以避免DDP的未使用参数错误
        self.freeze_unused_for_features_mode = False
    
    def set_features_only_mode(self, enabled=True):
        """
        设置为仅特征提取模式，冻结不会被使用的参数
        
        Args:
            enabled: 如果为True，冻结fc_mu、fc_logvar和dropout
        """
        self.freeze_unused_for_features_mode = enabled
        if enabled:
            # 冻结不会被使用的参数
            for param in self.fc_mu.parameters():
                param.requires_grad = False
            for param in self.fc_logvar.parameters():
                param.requires_grad = False
            for param in self.dropout.parameters():
                param.requires_grad = False

    def forward(self, x, return_features=False, return_multiscale=False):
        """
        前向传播，通过 ResNet50 编码器提取特征。

        参数:
            x: 输入张量，形状为 (batch_size, num_channels, image_size, image_size)
            return_features (bool): 若为 True，返回展平的特征向量；否则返回潜在分布的均值和对数方差。
            return_multiscale (bool): 若为 True，返回多尺度特征列表 [layer2, layer3, layer4]

        返回:
            若 return_multiscale=True：多尺度特征列表 [(B,512,H/8,W/8), (B,1024,H/16,W/16), (B,2048,H/32,W/32)]
            若 return_features=True：展平的特征张量。
            否则：(mu, logvar) 元组，表示潜在分布的均值和对数方差。
        """
        # 验证输入形状
        expected_shape = (self.num_channels, self.image_size, self.image_size)
        if x.shape[1:] != expected_shape:
            raise ValueError(f"期望输入形状 {expected_shape}，实际为 {x.shape[1:]}")

        # 使用混合精度训练，仅对卷积和池化层应用 autocast
        with autocast():
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            feat_layer2 = self.layer2(x)  # [B, 512, H/8, W/8]
            feat_layer3 = self.layer3(feat_layer2)  # [B, 1024, H/16, W/16]
            feat_layer4 = self.layer4(feat_layer3)  # [B, 2048, H/32, W/32]

            # 返回多尺度特征以提升分割精度
            if return_multiscale:
                # 确保返回的特征是float32类型，避免与后续模块的类型不匹配
                return [feat_layer2.float(), feat_layer3.float(), feat_layer4.float()]

            x = self.avgpool(feat_layer4)
            x = torch.flatten(x, 1)

        # 确保投影层输入为 float32，避免类型不匹配
        x = x.to(torch.float32)
        if return_features:
            return x

        # 如果不是return_features模式，计算mu和logvar
        x = self.dropout(x)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        # 对logvar进行更严格的约束，提高训练稳定性
        logvar = torch.clamp(logvar, min=-10, max=2)
        
        return mu, logvar

    def get_features(self, x, layers=[1, 2, 3, 4]):
        """
        提取 ResNet50 中间层的特征图。

        参数:
            x: 输入张量
            layers: 要返回特征的层索引列表（0=conv1, 1=layer1, 2=layer2, 3=layer3, 4=layer4）

        返回:
            指定层的特征图列表
        """
        features = []
        with torch.no_grad():
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            if 0 in layers:
                features.append(x)
            
            x = self.maxpool(x)
            x = self.layer1(x)
            if 1 in layers:
                features.append(x)
            
            x = self.layer2(x)
            if 2 in layers:
                features.append(x)
            
            x = self.layer3(x)
            if 3 in layers:
                features.append(x)
            
            x = self.layer4(x)
            if 4 in layers:
                features.append(x)
        
        return features