import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from granular.tools import soft_relation_of_views_gblists_tensor
from typing import List, Tuple, Union


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 1.0):
        """
        :param temperature: 温度参数，调节平滑度
        """
        super(ContrastiveLoss, self).__init__()
        self.t = temperature

    def forward(self, x: Union[List[Tensor], Tuple[Tensor]], indicate_matrix=None):
        """
        :param x: 多视图数据，已经经过投影的特征，特征维度相同
        :param indicate_matrix:
        :return: 对比损失, 正样本间的平均相似度，负样本间的平均相似度
        """
        num_view = len(x)
        num_smp = x[0].shape[0]
        num_ins = num_view * num_smp
        device = x[0].device
        # 沿第0个维度进行拼接
        x = torch.concat(x, dim=0)
        # 计算相似度，这里就是矩阵相乘
        norm_x = torch.norm(x, p=2, dim=1, keepdim=True)
        sim_x = x @ x.T / (norm_x @ norm_x.T + 1e-12)
        pos_mask = torch.eye(num_smp).repeat((num_view, num_view)).to(device)
        neg_mask = torch.ones_like(pos_mask).to(device) - pos_mask
        idx = torch.arange(0, num_ins)
        # 修正正样本对掩码
        pos_mask[idx, idx] = 0
        # 缺失部分既不可以当做正样本，也不可以当做负样本
        # N * V -> N * V
        if indicate_matrix is None:
            indicate_matrix = torch.ones((num_smp, num_view), dtype=torch.float32).to(device)
        indicate_matrix_extend = indicate_matrix.view((-1, 1))
        base_mask = indicate_matrix_extend @ indicate_matrix_extend.T
        neg_mask = neg_mask * base_mask
        pos_mask = pos_mask * base_mask
        # 只要得到相应的掩码，就可以计算损失
        # 考虑用cross entropy 重写
        sim_pos = pos_mask * sim_x / self.t
        sim_neg = neg_mask * sim_x / self.t
        exp_sim_neg = torch.sum(torch.exp(sim_neg), dim=1, keepdim=True).expand((num_ins, num_ins))
        expsum_sim = torch.exp(sim_pos) + exp_sim_neg
        # expsum_sim = exp_sim_neg
        loss = -(sim_pos - torch.log(expsum_sim) * pos_mask)
        avg_sim_pos = torch.sum(sim_pos) / torch.sum(pos_mask)
        avg_sim_neg = torch.sum(sim_neg) / (torch.sum(neg_mask))
        # return torch.sum(torch.as_tensor(loss)) / num_ins, avg_sim_pos, avg_sim_neg
        # 这里应该就是除以损失项的个数，所以应该是pos_mask.sum()
        return torch.sum(torch.as_tensor(loss)) / pos_mask.sum(), avg_sim_pos, avg_sim_neg


class ContrastiveLoss_v2(nn.Module):
    def __init__(self, temperature: float = 1.0):
        """
        :param temperature: 温度参数，调节平滑度
        :param neg_rate: 是否采样及相对于neg_rate的比例
        """
        super(ContrastiveLoss_v2, self).__init__()
        self.t = temperature

    def forward(self, x: Union[List[Tensor], Tuple[Tensor]], indicate_matrix=None):
        """
        :param x: 多视图数据，已经经过投影的特征，特征维度相同
        :param indicate_matrix:
        :return: 对比损失
        """
        num_view = len(x)
        num_smp = x[0].shape[0]
        num_ins = num_view * num_smp
        device = x[0].device
        # 沿第0个维度进行拼接
        x = torch.concat(x, dim=0)
        # 计算相似度，这里就是矩阵相乘
        norm_x = torch.norm(x, p=2, dim=1, keepdim=True)
        sim_x = x @ x.T / (norm_x @ norm_x.T + 1e-12)
        # 对比损失，这里要区分是否采样负样本，由于正样本比较少，因此总是全部使用
        pos_mask = torch.eye(num_smp).repeat((num_view, num_view)).to(device)
        neg_mask = torch.ones_like(pos_mask).to(device) - pos_mask
        idx = torch.arange(0, num_ins)
        # 修正正样本对掩码
        pos_mask[idx, idx] = 0
        logits = torch.exp(sim_x)
        log_prob = torch.log(logits) - torch.log((logits * neg_mask).sum(1, keepdim=True))
        mean_log_prob_pos = -(pos_mask * log_prob).sum(1) / pos_mask.sum(1)
        loss = mean_log_prob_pos.mean()
        return loss, 0, 0


class SharedAlignmentLoss(nn.Module):
    """
    结构软匹配引导的共享表示对齐：

        L_align = -1/|P| sum_(v,u,i) sum_(j in C_i^(v,u))
                  sg(W_ij^(v->u)) log( exp(D_ij) / sum_k exp(D_ik) )

    W 为粒球间的结构软关联（连续值，替代 mgbcc 中的硬 0/1 掩码），sg 表示停止梯度；
    D_ij 为共享表示 z_s 之间的余弦相似度（可为温度系数缩放）。
    """

    def __init__(self, temperature: float = 1.0):
        super(SharedAlignmentLoss, self).__init__()
        self.t = temperature

    def forward(self, zs: List[Tensor], mv_gblist):
        device = zs[0].device
        num_view = len(zs)
        loss = torch.tensor(0., device=device)
        num_terms = 0
        for v in range(num_view):
            for u in range(num_view):
                if v == u:
                    continue
                # 结构软关联 W^(v->u)，作为软目标且不传梯度
                w = soft_relation_of_views_gblists_tensor(mv_gblist[v], mv_gblist[u]).to(device)
                candidate = w > 0
                valid_rows = candidate.any(dim=1)
                if not bool(valid_rows.any()):
                    continue
                # 共享表示之间的相似度
                z_v = F.normalize(zs[v], p=2, dim=1)
                z_u = F.normalize(zs[u], p=2, dim=1)
                d = (z_v @ z_u.T) / self.t
                # 仅在候选集合 C_i^(v,u) 内做 softmax
                d = d.masked_fill(~candidate, torch.finfo(d.dtype).min)
                log_prob = F.log_softmax(d, dim=1)
                loss = loss - (w.detach() * log_prob).sum()
                num_terms += int(valid_rows.sum().item())
        return loss / max(num_terms, 1)


class DecorrelationLoss(nn.Module):
    """
    共享—互补去冗余：先对特征维度中心化，再计算跨协方差 C_sc^(v)，
    最小化其 Frobenius 范数的平方，使两个分支的各维线性无关。
    """

    def forward(self, zs: List[Tensor], zc: List[Tensor]):
        device = zs[0].device
        num_view = len(zs)
        loss = torch.tensor(0., device=device)
        for v in range(num_view):
            z_s_centered = zs[v] - zs[v].mean(dim=0, keepdim=True)
            z_c_centered = zc[v] - zc[v].mean(dim=0, keepdim=True)
            num_balls = z_s_centered.shape[0]
            c_sc = (z_s_centered.T @ z_c_centered) / num_balls
            loss = loss + torch.sum(c_sc ** 2)
        return loss / num_view


class GranularReconstructionLoss(nn.Module):
    """
    联合重构约束：拼接两个分支后由解码器恢复增强型粒球表示，
    L_rec^GB = 1/V sum_v 1/G_v sum_i ||q_i^(v) - qhat_i^(v)||_2^2
    """

    def forward(self, qs: List[Tensor], q_recs: List[Tensor]):
        device = qs[0].device
        num_view = len(qs)
        loss = torch.tensor(0., device=device)
        for v in range(num_view):
            num_balls = qs[v].shape[0]
            loss = loss + F.mse_loss(q_recs[v], qs[v], reduction='sum') / num_balls
        return loss / num_view
