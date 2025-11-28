import math
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import confusion_matrix

from PIL import Image

from sklearn.metrics import f1_score, jaccard_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from preprocess_dataset.MoNu import MonuDataset


def calculate_binary_metrics(pred, target):
    """
    计算二分类分割的所有指标

    Args:
        pred: 预测结果，numpy数组，0-1范围
        target: 真实标签，numpy数组，0-1范围

    Returns:
        dict: 包含所有指标的字典
    """
    # 确保输入是二值
    pred_binary = (pred > 0.5).astype(np.uint8)
    target_binary = (target > 0.5).astype(np.uint8)

    # 计算混淆矩阵元素
    pred_flat = pred_binary.flatten()
    target_flat = target_binary.flatten()

    # 避免全零的情况
    if np.sum(pred_flat) == 0 and np.sum(target_flat) == 0:
        # 都为背景，全对
        return {
            'dice': 1.0,
            'miou': 1.0,
            'accuracy': 1.0,
            'precision': 1.0,
            'recall': 1.0,
            'f1': 1.0,
            'hd': 0.0,
            'asd': 0.0
        }
    elif np.sum(pred_flat) == 0 or np.sum(target_flat) == 0:
        # 一个全零，一个不全零
        return {
            'dice': 0.0,
            'miou': 0.0,
            'accuracy': np.mean(pred_flat == target_flat),
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'hd': np.inf,
            'asd': np.inf
        }

    # 计算基本指标
    tp = np.sum((pred_flat == 1) & (target_flat == 1))
    fp = np.sum((pred_flat == 1) & (target_flat == 0))
    fn = np.sum((pred_flat == 0) & (target_flat == 1))
    tn = np.sum((pred_flat == 0) & (target_flat == 0))

    # 计算各项指标
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    miou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0  # IoU for foreground class
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = dice  # Dice coefficient就是F1 score

    # 计算Hausdorff Distance
    try:
        pred_coords = np.array(np.where(pred_binary > 0)).T
        target_coords = np.array(np.where(target_binary > 0)).T

        if len(pred_coords) == 0 or len(target_coords) == 0:
            hd = np.inf
        else:
            hd_forward = directed_hausdorff(pred_coords, target_coords)[0]
            hd_backward = directed_hausdorff(target_coords, pred_coords)[0]
            hd = max(hd_forward, hd_backward)
    except:
        hd = np.inf

    # 计算Average Surface Distance (ASD)
    try:
        if np.sum(pred_binary) > 0 and np.sum(target_binary) > 0:
            # 计算预测边界到真实边界的距离
            pred_dist = distance_transform_edt(1 - pred_binary)
            target_dist = distance_transform_edt(1 - target_binary)

            pred_boundary = (pred_binary > 0) & (pred_dist == 1)
            target_boundary = (target_binary > 0) & (target_dist == 1)

            if np.sum(pred_boundary) > 0 and np.sum(target_boundary) > 0:
                pred_to_target = pred_dist[target_boundary].mean()
                target_to_pred = target_dist[pred_boundary].mean()
                asd = (pred_to_target + target_to_pred) / 2
            else:
                asd = np.inf
        else:
            asd = np.inf
    except:
        asd = np.inf

    return {
        'dice': dice,
        'miou': miou,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'hd': hd,
        'asd': asd
    }


def calculate_metrics(x, gt):
    predict = x.detach().cpu().numpy().astype('uint8')
    target = gt.detach().cpu().numpy().astype('uint8')
    return f1_score(target.flatten(), predict.flatten()), jaccard_score(target.flatten(), predict.flatten()),

def set_random_seed_for_iterations(seed):
    """Set random seed.
    Args:
        seed (int): Seed to be used.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def sampling_major_vote_func(pos_coeff, sample_from_model, netG, output_folder, dataset, logger, step, args, device):
    batch_size = 1
    if isinstance(dataset, MonuDataset):
        major_vote_number = 5
    else:
        major_vote_number = 30
    loader = DataLoader(dataset, batch_size=batch_size)
    loader_iter = iter(loader)
    n_rounds = len(loader_iter)

    f1_score_list = []
    miou_list = []
    dice_list = []
    accuracy_list = []
    precision_list = []
    recall_list = []
    hd_list = []
    asd_list = []

    with torch.no_grad():
        for _ in tqdm(range(n_rounds), desc="Generating image samples for Dice and mIoU evaluation."):
            gt_mask, condition_on, name = next(loader_iter)
            set_random_seed_for_iterations(major_vote_number)
            gt_mask = (gt_mask + 1.0) / 2.0
            condition_on = condition_on["conditioned_image"]
            former_frame_for_feature_extraction = condition_on.to(device)
            gt_mask = gt_mask.to(device)

            for i in range(gt_mask.shape[0]):
                gt_img = Image.fromarray((gt_mask[i][0].detach().cpu().numpy() - 1).astype(np.uint8))
                gt_img.save(os.path.join(output_folder, f"{name[i]}_gt.png"))

            if isinstance(dataset, MonuDataset):
                _, _, W, H = former_frame_for_feature_extraction.shape
                kernel_size = dataset.image_size
                stride = 256
                patches = []

                for y, x in np.ndindex((((W - kernel_size) // stride) + 1, ((H - kernel_size) // stride) + 1)):
                    y = y * stride
                    x = x * stride
                    patches.append(former_frame_for_feature_extraction[0,
                                   :,
                                   y: min(y + kernel_size, W),
                                   x: min(x + kernel_size, H)])
                patches = torch.stack(patches)

                major_vote_list = []
                for i in range(major_vote_number):
                    x_list = []

                    for index in range(math.ceil(patches.shape[0] / 4)):
                        model_kwargs = {"conditioned_image": patches[index * 4: min((index + 1) * 4, patches.shape[0])]}
                        x_t_1 = torch.randn_like(
                            torch.zeros(model_kwargs["conditioned_image"].shape[0], gt_mask.shape[1],
                                        model_kwargs["conditioned_image"].shape[2],
                                        model_kwargs["conditioned_image"].shape[3])).to(device)
                        y_cond = model_kwargs["conditioned_image"]

                        x = sample_from_model(pos_coeff, netG, args.num_timesteps, x_t_1, y_cond, args)

                        x_list.append(x)
                    out = torch.cat(x_list)

                    output = torch.zeros((former_frame_for_feature_extraction.shape[0], gt_mask.shape[1],
                                          former_frame_for_feature_extraction.shape[2],
                                          former_frame_for_feature_extraction.shape[3]))
                    idx_sum = torch.zeros((former_frame_for_feature_extraction.shape[0], gt_mask.shape[1],
                                           former_frame_for_feature_extraction.shape[2],
                                           former_frame_for_feature_extraction.shape[3]))
                    for index, val in enumerate(out):
                        y, x = np.unravel_index(index,
                                                (((W - kernel_size) // stride) + 1, ((H - kernel_size) // stride) + 1))
                        y = y * stride
                        x = x * stride

                        idx_sum[0,
                        :,
                        y: min(y + kernel_size, W),
                        x: min(x + kernel_size, H)] += 1

                        output[0,
                        :,
                        y: min(y + kernel_size, W),
                        x: min(x + kernel_size, H)] += val[:, :min(y + kernel_size, W) - y,
                                                       :min(x + kernel_size, H) - x].cpu().data.numpy()

                    output = output / idx_sum
                    major_vote_list.append(output)

                x = torch.cat(major_vote_list)

            else:
                model_kwargs = {
                    "conditioned_image": torch.cat([former_frame_for_feature_extraction] * major_vote_number)}

                x_t_1 = torch.randn_like(
                    torch.zeros(major_vote_number, gt_mask.shape[1],
                                model_kwargs["conditioned_image"].shape[2],
                                model_kwargs["conditioned_image"].shape[3])).to(device)
                y_cond = model_kwargs["conditioned_image"]

                x = sample_from_model(pos_coeff, netG, args.num_timesteps, x_t_1, y_cond, args)

            x = (x + 1.0) / 2.0
            if x.shape[2] != gt_mask.shape[2] or x.shape[3] != gt_mask.shape[3]:
                x = F.interpolate(x, gt_mask.shape[2:], mode='bilinear')

            x = torch.clamp(x, 0.0, 1.0)

            x = x.mean(dim=0, keepdim=True).round()

            for i in range(x.shape[0]):
                # save as outer training ids
                out_img = Image.fromarray((x[i][0].detach().cpu().numpy() - 1).astype(np.uint8))
                out_img.save(os.path.join(output_folder, f"{name[i]}_model_output.png"))

            for index, (gt_im, out_im) in enumerate(zip(gt_mask, x)):
                ### We need to ensure that the background is 0 and the foreground (object) is 1
                if isinstance(dataset, MonuDataset):
                    metrics = calculate_binary_metrics(out_im[0].cpu().numpy(), gt_im[0].cpu().numpy())
                else:
                    metrics = calculate_binary_metrics((-out_im[0] + 1).cpu().numpy(), (-gt_mask[0].squeeze() + 1).cpu().numpy())

                f1_score_list.append(metrics['f1'])
                miou_list.append(metrics['miou'])
                dice_list.append(metrics['dice'])
                accuracy_list.append(metrics['accuracy'])
                precision_list.append(metrics['precision'])
                recall_list.append(metrics['recall'])
                hd_list.append(metrics['hd'])
                asd_list.append(metrics['asd'])

                # 每100张图片输出一次详细信息，减少日志冗余
                if (index + 1) % 100 == 0:
                    logger.info(f"Processed {index + 1} images - Latest: {name[index]} | "
                              f"Dice: {dice_list[-1]:.4f} | mIoU: {miou_list[-1]:.4f} | "
                              f"Acc: {accuracy_list[-1]:.4f} | Prec: {precision_list[-1]:.4f} | "
                              f"Rec: {recall_list[-1]:.4f} | F1: {f1_score_list[-1]:.4f} | "
                              f"HD: {hd_list[-1]:.2f} | ASD: {asd_list[-1]:.2f}")

    my_length = len(miou_list)
    length_of_data = torch.tensor(len(miou_list), device=device)
    gathered_length_of_data = [torch.tensor(1, device=device) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered_length_of_data, length_of_data)
    max_len = torch.max(torch.stack(gathered_length_of_data))

    # 为所有指标创建tensor
    iou_tensor = torch.tensor(miou_list + [torch.tensor(-1)] * (max_len - my_length), device=device)
    f1_tensor = torch.tensor(f1_score_list + [torch.tensor(-1)] * (max_len - my_length), device=device)
    dice_tensor = torch.tensor(dice_list + [torch.tensor(-1)] * (max_len - my_length), device=device)
    accuracy_tensor = torch.tensor(accuracy_list + [torch.tensor(-1)] * (max_len - my_length), device=device)
    precision_tensor = torch.tensor(precision_list + [torch.tensor(-1)] * (max_len - my_length), device=device)
    recall_tensor = torch.tensor(recall_list + [torch.tensor(-1)] * (max_len - my_length), device=device)
    hd_tensor = torch.tensor(hd_list + [torch.tensor(-1)] * (max_len - my_length), device=device)
    asd_tensor = torch.tensor(asd_list + [torch.tensor(-1)] * (max_len - my_length), device=device)

    # 为所有指标创建收集列表
    gathered_miou = [torch.ones_like(iou_tensor) * -1 for _ in range(dist.get_world_size())]
    gathered_f1 = [torch.ones_like(f1_tensor) * -1 for _ in range(dist.get_world_size())]
    gathered_dice = [torch.ones_like(dice_tensor) * -1 for _ in range(dist.get_world_size())]
    gathered_accuracy = [torch.ones_like(accuracy_tensor) * -1 for _ in range(dist.get_world_size())]
    gathered_precision = [torch.ones_like(precision_tensor) * -1 for _ in range(dist.get_world_size())]
    gathered_recall = [torch.ones_like(recall_tensor) * -1 for _ in range(dist.get_world_size())]
    gathered_hd = [torch.ones_like(hd_tensor) * -1 for _ in range(dist.get_world_size())]
    gathered_asd = [torch.ones_like(asd_tensor) * -1 for _ in range(dist.get_world_size())]

    # 收集所有进程的数据
    dist.all_gather(gathered_miou, iou_tensor)
    dist.all_gather(gathered_f1, f1_tensor)
    dist.all_gather(gathered_dice, dice_tensor)
    dist.all_gather(gathered_accuracy, accuracy_tensor)
    dist.all_gather(gathered_precision, precision_tensor)
    dist.all_gather(gathered_recall, recall_tensor)
    dist.all_gather(gathered_hd, hd_tensor)
    dist.all_gather(gathered_asd, asd_tensor)

    logger.info("="*80)
    logger.info("Evaluation Summary - Comprehensive Metrics")
    logger.info("="*80)

    # 处理并输出各项指标
    gathered_miou = torch.cat(gathered_miou)
    gathered_miou = gathered_miou[gathered_miou != -1]
    logger.info(f"Mean IoU (mIoU):     {gathered_miou.mean():.4f} ± {gathered_miou.std():.4f}")

    gathered_dice = torch.cat(gathered_dice)
    gathered_dice = gathered_dice[gathered_dice != -1]
    logger.info(f"Dice Coefficient:    {gathered_dice.mean():.4f} ± {gathered_dice.std():.4f}")

    gathered_f1 = torch.cat(gathered_f1)
    gathered_f1 = gathered_f1[gathered_f1 != -1]
    logger.info(f"F1 Score:            {gathered_f1.mean():.4f} ± {gathered_f1.std():.4f}")

    gathered_accuracy = torch.cat(gathered_accuracy)
    gathered_accuracy = gathered_accuracy[gathered_accuracy != -1]
    logger.info(f"Accuracy:            {gathered_accuracy.mean():.4f} ± {gathered_accuracy.std():.4f}")

    gathered_precision = torch.cat(gathered_precision)
    gathered_precision = gathered_precision[gathered_precision != -1]
    logger.info(f"Precision:           {gathered_precision.mean():.4f} ± {gathered_precision.std():.4f}")

    gathered_recall = torch.cat(gathered_recall)
    gathered_recall = gathered_recall[gathered_recall != -1]
    logger.info(f"Recall:              {gathered_recall.mean():.4f} ± {gathered_recall.std():.4f}")

    gathered_hd = torch.cat(gathered_hd)
    gathered_hd = gathered_hd[(gathered_hd != -1) & (gathered_hd != float('inf'))]
    if len(gathered_hd) > 0:
        logger.info(f"Hausdorff Distance:  {gathered_hd.mean():.2f} ± {gathered_hd.std():.2f}")
    else:
        logger.info("Hausdorff Distance:  N/A (no valid samples)")

    gathered_asd = torch.cat(gathered_asd)
    gathered_asd = gathered_asd[(gathered_asd != -1) & (gathered_asd != float('inf'))]
    if len(gathered_asd) > 0:
        logger.info(f"Avg Surface Distance:{gathered_asd.mean():.2f} ± {gathered_asd.std():.2f}")
    else:
        logger.info("Avg Surface Distance: N/A (no valid samples)")

    logger.info(f"Total samples evaluated: {len(gathered_miou)}")
    logger.info("="*80)

    dist.barrier()
    return gathered_miou.mean().item(), gathered_f1.mean().item()
