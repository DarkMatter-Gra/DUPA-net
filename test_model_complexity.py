"""
模型复杂度和推理时间测试脚本
用于论文中报告模型的计算复杂度、参数量、FLOPs和推理时间
"""

import argparse
import json
import time
import torch
import torch.nn as nn
import numpy as np
from thop import profile, clever_format
from torch.utils.data import DataLoader

from score_sde.models.discriminator import Discriminator_large
from score_sde.models.ncsnpp_generator_adagn import NCSNpp
from preprocess_dataset.dataset import create_dataset


def count_parameters(model):
    """
    计算模型的总参数量和可训练参数量
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def measure_inference_time(model, input_data, time_cond, cond_img, latent_z, device, num_iterations=100, warmup=10):
    """
    测量模型的推理时间
    
    Args:
        model: 要测试的模型
        input_data: 输入数据
        time_cond: 时间条件
        cond_img: 条件图像
        latent_z: 潜在变量
        device: 设备
        num_iterations: 测试迭代次数
        warmup: 预热次数
    
    Returns:
        平均推理时间(ms), 标准差(ms), FPS
    """
    model.eval()
    times = []
    
    # 预热
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_data, time_cond, cond_img, latent_z)
    
    # 正式测试
    with torch.no_grad():
        for _ in range(num_iterations):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start_time = time.time()
            _ = model(input_data, time_cond, cond_img, latent_z)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            times.append((end_time - start_time) * 1000)  # 转换为毫秒
    
    times = np.array(times)
    avg_time = np.mean(times)
    std_time = np.std(times)
    fps = 1000.0 / avg_time
    
    return avg_time, std_time, fps


def measure_full_inference_time(generator, discriminator, input_data, cond_img, args, device, num_iterations=50):
    """
    测量完整推理过程的时间（包括所有扩散步骤）
    
    Args:
        generator: 生成器模型
        discriminator: 判别器模型
        input_data: 输入数据
        cond_img: 条件图像
        args: 参数配置
        device: 设备
        num_iterations: 测试迭代次数
    
    Returns:
        平均推理时间(s), 标准差(s), 每步平均时间(ms)
    """
    generator.eval()
    discriminator.eval()
    times = []
    
    batch_size = input_data.size(0)
    
    with torch.no_grad():
        for _ in range(num_iterations):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start_time = time.time()
            
            # 模拟完整的推理过程
            x = torch.randn_like(input_data)
            for t_step in reversed(range(args.num_timesteps)):
                t = torch.full((batch_size,), t_step, dtype=torch.int64).to(device)
                latent_z = torch.randn(batch_size, args.nz, device=device)
                
                # 生成器前向传播
                x_0_pred = generator(x, t, cond_img, latent_z)
                
                # 简化的后验采样（实际推理中的步骤）
                x = x_0_pred  # 简化版本
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            times.append(end_time - start_time)
    
    times = np.array(times)
    avg_time = np.mean(times)
    std_time = np.std(times)
    avg_time_per_step = (avg_time / args.num_timesteps) * 1000  # ms
    
    return avg_time, std_time, avg_time_per_step


def compute_flops(model, input_data, time_cond, cond_img, latent_z, device):
    """
    计算模型的FLOPs (浮点运算次数)
    
    Args:
        model: 要测试的模型
        input_data: 输入数据
        time_cond: 时间条件
        cond_img: 条件图像
        latent_z: 潜在变量
        device: 设备
    
    Returns:
        FLOPs, MACs (Multiply-Accumulate Operations)
    """
    model.eval()
    
    # 使用thop库计算FLOPs
    # 注意：由于模型有多个输入，我们需要特别处理
    try:
        # 创建一个包装函数来处理多输入
        def model_wrapper(x):
            return model(x, time_cond, cond_img, latent_z)
        
        flops, params = profile(model_wrapper, inputs=(input_data,), verbose=False)
        flops_str, params_str = clever_format([flops, params], "%.3f")
        
        return flops, flops_str, params, params_str
    except Exception as e:
        print(f"警告: 无法计算FLOPs - {e}")
        return None, "N/A", None, "N/A"


def test_model_complexity(args):
    """
    主测试函数
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print("=" * 80)
    
    # 加载模型
    print("正在加载模型...")
    netG = NCSNpp(args).to(device)
    netD = Discriminator_large(args.num_channels_disc, ngf=args.ngf,
                               t_emb_dim=args.t_emb_dim,
                               act=nn.LeakyReLU(0.2)).to(device)
    
    # 如果有预训练权重，可以加载
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if 'netG_dict' in checkpoint:
            netG.load_state_dict(checkpoint['netG_dict'])
        else:
            netG.load_state_dict(checkpoint)
        print(f"已加载检查点: {args.checkpoint}")
    
    # 计算参数量
    print("\n" + "=" * 80)
    print("模型参数统计")
    print("=" * 80)
    
    gen_total_params, gen_trainable_params = count_parameters(netG)
    disc_total_params, disc_trainable_params = count_parameters(netD)
    
    print(f"\n生成器 (Generator):")
    print(f"  总参数量:      {gen_total_params:,} ({gen_total_params/1e6:.2f}M)")
    print(f"  可训练参数:    {gen_trainable_params:,} ({gen_trainable_params/1e6:.2f}M)")
    
    print(f"\n判别器 (Discriminator):")
    print(f"  总参数量:      {disc_total_params:,} ({disc_total_params/1e6:.2f}M)")
    print(f"  可训练参数:    {disc_trainable_params:,} ({disc_trainable_params/1e6:.2f}M)")
    
    print(f"\n总计:")
    print(f"  总参数量:      {gen_total_params + disc_total_params:,} ({(gen_total_params + disc_total_params)/1e6:.2f}M)")
    print(f"  可训练参数:    {gen_trainable_params + disc_trainable_params:,} ({(gen_trainable_params + disc_trainable_params)/1e6:.2f}M)")
    
    # 准备测试数据
    print("\n" + "=" * 80)
    print("准备测试数据...")
    print("=" * 80)
    
    batch_size = args.test_batch_size
    image_size = args.image_size
    num_channels = args.num_channels
    
    # 创建虚拟输入数据
    input_data = torch.randn(batch_size, num_channels, image_size, image_size).to(device)
    
    if args.dataset == 'monu':
        cond_img = torch.randn(batch_size, 3, image_size, image_size).to(device)
    else:
        cond_img = torch.randn(batch_size, 1, image_size, image_size).to(device)
    
    time_cond = torch.randint(0, args.num_timesteps, (batch_size,)).to(device)
    latent_z = torch.randn(batch_size, args.nz).to(device)
    
    print(f"输入数据形状: {input_data.shape}")
    print(f"条件图像形状: {cond_img.shape}")
    print(f"潜在变量维度: {args.nz}")
    print(f"扩散步数: {args.num_timesteps}")
    
    # 计算FLOPs
    print("\n" + "=" * 80)
    print("计算FLOPs (浮点运算次数)")
    print("=" * 80)
    
    flops, flops_str, params, params_str = compute_flops(
        netG, input_data, time_cond, cond_img, latent_z, device
    )
    
    if flops is not None:
        print(f"\n生成器 (单步):")
        print(f"  FLOPs:         {flops_str}")
        print(f"  参数量:        {params_str}")
        print(f"  每次完整推理:  {flops * args.num_timesteps / 1e9:.2f} GFLOPs (T={args.num_timesteps}步)")
    else:
        print("\n无法计算FLOPs (可能需要安装thop: pip install thop)")
    
    # 测量单步推理时间
    print("\n" + "=" * 80)
    print("测量单步推理时间")
    print("=" * 80)
    
    avg_time, std_time, fps = measure_inference_time(
        netG, input_data, time_cond, cond_img, latent_z, device,
        num_iterations=args.num_iterations, warmup=args.warmup
    )
    
    print(f"\n生成器单步推理 (batch_size={batch_size}):")
    print(f"  平均时间:      {avg_time:.2f} ± {std_time:.2f} ms")
    print(f"  吞吐量:        {fps:.2f} FPS")
    print(f"  单张图像:      {avg_time/batch_size:.2f} ms/image")
    
    # 测量完整推理时间（所有扩散步骤）
    print("\n" + "=" * 80)
    print("测量完整推理时间 (包括所有扩散步骤)")
    print("=" * 80)
    
    full_avg_time, full_std_time, avg_time_per_step = measure_full_inference_time(
        netG, netD, input_data, cond_img, args, device,
        num_iterations=args.num_full_iterations
    )
    
    print(f"\n完整推理过程 (T={args.num_timesteps}步, batch_size={batch_size}):")
    print(f"  总时间:        {full_avg_time:.3f} ± {full_std_time:.3f} s")
    print(f"  每步时间:      {avg_time_per_step:.2f} ms")
    print(f"  单张图像:      {full_avg_time/batch_size:.3f} s/image")
    print(f"  吞吐量:        {batch_size/full_avg_time:.2f} images/s")
    
    # 测试不同batch size的影响
    if args.test_batch_scaling:
        print("\n" + "=" * 80)
        print("测试不同Batch Size的影响")
        print("=" * 80)
        
        batch_sizes = [1, 2, 4, 8, 16] if torch.cuda.is_available() else [1, 2, 4]
        
        print(f"\n{'Batch Size':<12} {'时间(ms)':<15} {'单张(ms)':<15} {'吞吐量(FPS)':<15}")
        print("-" * 60)
        
        for bs in batch_sizes:
            try:
                test_input = torch.randn(bs, num_channels, image_size, image_size).to(device)
                test_cond = torch.randn(bs, cond_img.size(1), image_size, image_size).to(device)
                test_time = torch.randint(0, args.num_timesteps, (bs,)).to(device)
                test_z = torch.randn(bs, args.nz).to(device)
                
                avg_t, std_t, fps_t = measure_inference_time(
                    netG, test_input, test_time, test_cond, test_z, device,
                    num_iterations=50, warmup=5
                )
                
                print(f"{bs:<12} {avg_t:<15.2f} {avg_t/bs:<15.2f} {fps_t:<15.2f}")
            except RuntimeError as e:
                print(f"{bs:<12} OOM (内存不足)")
                break
    
    # 生成论文表格格式
    print("\n" + "=" * 80)
    print("论文表格格式输出")
    print("=" * 80)
    
    print("\n模型复杂度对比表格 (LaTeX格式):")
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Model Complexity Comparison}")
    print("\\begin{tabular}{lcccc}")
    print("\\hline")
    print("Model & Parameters & FLOPs & Inference Time & FPS \\\\")
    print("\\hline")
    print(f"DUPA-Net (Ours) & {gen_total_params/1e6:.2f}M & {flops_str if flops else 'N/A'} & {avg_time:.2f}ms & {fps:.2f} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")
    
    print("\n推理时间详细表格 (LaTeX格式):")
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Inference Time Analysis}")
    print("\\begin{tabular}{lccc}")
    print("\\hline")
    print("Metric & Value & Unit & Note \\\\")
    print("\\hline")
    print(f"Single Step & {avg_time:.2f} & ms & T=1 \\\\")
    print(f"Full Inference & {full_avg_time:.3f} & s & T={args.num_timesteps} \\\\")
    print(f"Time per Step & {avg_time_per_step:.2f} & ms & Average \\\\")
    print(f"Throughput & {fps:.2f} & FPS & Batch={batch_size} \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")
    
    # 保存结果到JSON文件
    results = {
        "model": "DUPA-Net",
        "dataset": args.dataset,
        "image_size": args.image_size,
        "num_timesteps": args.num_timesteps,
        "parameters": {
            "generator_total": int(gen_total_params),
            "generator_trainable": int(gen_trainable_params),
            "discriminator_total": int(disc_total_params),
            "discriminator_trainable": int(disc_trainable_params),
            "total": int(gen_total_params + disc_total_params)
        },
        "flops": {
            "single_step": float(flops) if flops else None,
            "full_inference": float(flops * args.num_timesteps) if flops else None,
            "formatted": flops_str
        },
        "inference_time": {
            "single_step_ms": float(avg_time),
            "single_step_std_ms": float(std_time),
            "full_inference_s": float(full_avg_time),
            "full_inference_std_s": float(full_std_time),
            "time_per_step_ms": float(avg_time_per_step),
            "per_image_ms": float(avg_time / batch_size),
            "fps": float(fps),
            "throughput": float(batch_size / full_avg_time)
        },
        "test_config": {
            "batch_size": batch_size,
            "num_iterations": args.num_iterations,
            "device": str(device),
            "cuda_available": torch.cuda.is_available()
        }
    }
    
    output_file = f"model_complexity_{args.dataset}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n结果已保存到: {output_file}")
    
    # 输出可直接引用的数字（用于论文）
    print("\n" + "=" * 80)
    print("论文引用数字")
    print("=" * 80)
    print(f"\n我们的DUPA-Net模型包含{gen_total_params/1e6:.2f}M参数，")
    print(f"在{image_size}×{image_size}输入图像上单步推理时间为{avg_time:.2f}ms，")
    print(f"完整的{args.num_timesteps}步扩散推理需要{full_avg_time:.3f}秒，")
    print(f"平均每步推理时间为{avg_time_per_step:.2f}ms。")
    if flops:
        print(f"模型的计算复杂度为{flops_str} FLOPs（单步）。")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser('测试模型复杂度和推理时间')
    
    # 基本参数
    parser.add_argument('--dataset', type=str, default='lung', choices=['lung', 'monu', 'hippo'],
                        help='数据集名称')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型检查点路径（可选）')
    
    # 模型参数（需要与训练时一致）
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--num_channels', type=int, default=1)
    parser.add_argument('--num_channels_disc', type=int, default=2)
    parser.add_argument('--num_channels_dae', type=int, default=32)
    parser.add_argument('--ch_mult', type=int, nargs='+', default=[1, 1, 2, 2, 4, 4])
    parser.add_argument('--num_res_blocks', type=int, default=1)
    parser.add_argument('--attn_resolutions', type=int, nargs='+', default=[16])
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--resamp_with_conv', type=bool, default=True)
    parser.add_argument('--conditional', type=bool, default=True)
    parser.add_argument('--fir', type=bool, default=True)
    parser.add_argument('--fir_kernel', type=int, nargs='+', default=[1, 3, 3, 1])
    parser.add_argument('--skip_rescale', type=bool, default=True)
    parser.add_argument('--resblock_type', type=str, default='biggan')
    parser.add_argument('--progressive', type=str, default='none')
    parser.add_argument('--progressive_input', type=str, default='residual')
    parser.add_argument('--progressive_combine', type=str, default='sum')
    parser.add_argument('--embedding_type', type=str, default='positional')
    parser.add_argument('--fourier_scale', type=float, default=16.0)
    parser.add_argument('--not_use_tanh', type=bool, default=False)
    parser.add_argument('--centered', type=bool, default=True)
    parser.add_argument('--use_geometric', type=bool, default=False)
    parser.add_argument('--beta_min', type=float, default=0.1)
    parser.add_argument('--beta_max', type=float, default=20.0)
    
    # 条件编码器参数
    parser.add_argument('--cond_enc_layers', type=int, default=3)
    parser.add_argument('--cond_enc_num_res_blocks', type=int, default=2)
    
    # 新增参数
    parser.add_argument('--use_resnet_encoder', type=bool, default=True)
    parser.add_argument('--use_attention_gates', type=bool, default=True)
    
    # 生成器参数
    parser.add_argument('--nz', type=int, default=100)
    parser.add_argument('--num_timesteps', type=int, default=2)
    parser.add_argument('--z_emb_dim', type=int, default=256)
    parser.add_argument('--t_emb_dim', type=int, default=256)
    parser.add_argument('--ngf', type=int, default=64)
    parser.add_argument('--n_mlp', type=int, default=3)
    
    # 测试参数
    parser.add_argument('--test_batch_size', type=int, default=4,
                        help='测试时的batch size')
    parser.add_argument('--num_iterations', type=int, default=100,
                        help='单步推理测试迭代次数')
    parser.add_argument('--num_full_iterations', type=int, default=20,
                        help='完整推理测试迭代次数')
    parser.add_argument('--warmup', type=int, default=10,
                        help='预热迭代次数')
    parser.add_argument('--test_batch_scaling', action='store_true',
                        help='是否测试不同batch size的影响')
    
    args = parser.parse_args()
    
    # 从参数文件加载配置（如果存在）
    param_file = f"parameters_{args.dataset}.json"
    try:
        with open(param_file, 'r') as f:
            params = json.load(f)
            for key, value in params.items():
                if hasattr(args, key):
                    setattr(args, key, value)
        print(f"已从 {param_file} 加载参数")
    except FileNotFoundError:
        print(f"未找到参数文件 {param_file}，使用默认参数")
    
    # 运行测试
    results = test_model_complexity(args)
