import argparse
import os.path as path

import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchsummary import summary

from granular.base import MVGBList
from granular.granular_loss import MultiviewGCLoss
from model.autoencoder import MultiviewAutoEncoder, Normalize, GranularDisentanglement
from model.loss import ContrastiveLoss, SharedAlignmentLoss, DecorrelationLoss, GranularReconstructionLoss
from utils.common import load_json, init_torch
from utils.dataset import MultiviewDataset
from utils.score import cluster_metric

from itertools import product
import numpy as np

import warnings
warnings.filterwarnings("ignore")


def sample_level_q(hidden, k=6):
    """
    评估阶段把每个样本看成一个单样本粒球：q_i = [h_i, r_i]。
    半径 r_i 取该样本 k 近邻的平均距离，使样本级表示与训练时的粒球表示分布一致。
    """
    h = hidden.detach()
    h_np = h.cpu().numpy()
    k = min(k, len(h_np))
    if k <= 1:
        r = np.zeros(len(h_np), dtype=np.float32)
    else:
        neighbors = NearestNeighbors(n_neighbors=k).fit(h_np)
        dist, _ = neighbors.kneighbors(h_np)
        # 第一列是样本自身（距离为 0），予以排除
        r = dist[:, 1:].mean(axis=1)
    r = torch.as_tensor(r, dtype=h.dtype, device=h.device).view(-1, 1)
    return torch.cat([h, r], dim=1)


def run_on_setting(args, **kwargs):
    # 读取全局参数
    global_params = load_json(args.global_config)
    # 设置数据集相关设置的路径，默认与全局配置在同一文件夹下
    if global_params["config"] is None:
        config_path = path.dirname(args.global_config)
        global_params["config"] = path.join(config_path, args.dataset + ".json")
    # 随机数种子
    init_torch(seed=global_params["seed"])
    # 读取数据集特定的参数
    ds_config = load_json(global_params["config"])

    # 优先级：kwargs > ds_config > global_params
    for key in global_params:
        if key not in ds_config:
            ds_config[key] = global_params[key]
    for key in kwargs:
        ds_config[key] = kwargs[key]
    # 读取数据集
    src = ds_config["src"]
    ds_path = path.join(src, ds_config["parent"], args.dataset + ".mat")
    mv_dataset = MultiviewDataset(ds_path, ds_config["device"], views=ds_config["select_views"], normalize=ds_config["normalize"])
    # 构建数据加载器
    batch_size = ds_config["batch_size"]
    if batch_size == -1:
        batch_size = len(mv_dataset)
    # 如果是先基于cpu加载数据，再放到gpu上，则num_workers可以设置大于0
    dataloader = DataLoader(mv_dataset, batch_size, shuffle=True, num_workers=0)
    # 构建模型
    mv_aes = MultiviewAutoEncoder(mv_dataset.view_dims, ds_config["latent_dim"],
                                  ds_config["autoencoder"]["mid_archs"], ds_config["use_linear_projection"])
    # 在编码层后，加一层标准化层
    for v in range(mv_dataset.num_view):
        mv_aes[v].encoder.middle_layers.append(Normalize())
    mv_aes.to(ds_config["device"])
    summary(mv_aes[0], (mv_dataset.view_dims[0],))
    # 粒球级共享—互补解耦模块
    dcfg = ds_config.get("disentangle", {})
    use_disentangle = bool(dcfg.get("enabled", True))
    if use_disentangle:
        disentangler = GranularDisentanglement(
            q_dim=ds_config["latent_dim"] + 1,  # q = [center, radius]
            num_view=mv_dataset.num_view,
            shared_dim=dcfg.get("shared_dim") or ds_config["latent_dim"],
            comp_dim=dcfg.get("comp_dim") or ds_config["latent_dim"],
            hidden_dims=dcfg.get("hidden_dims", (256, 128)))
        disentangler.to(ds_config["device"])
    # 优化器
    model_params = list(mv_aes.parameters())
    if use_disentangle:
        model_params += list(disentangler.parameters())
    optimizer = torch.optim.Adam(model_params,
                                 lr=ds_config["learning_rate"],
                                 weight_decay=ds_config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=ds_config["epochs"], eta_min=0.)

    weights = ds_config["loss_weights"]
    kmeans = KMeans(n_clusters=mv_dataset.num_class, n_init="auto", random_state=ds_config["seed"])
    criterion_rec = nn.MSELoss()
    criterion_gra = MultiviewGCLoss()
    criterion_ins = ContrastiveLoss()
    if use_disentangle:
        criterion_align = SharedAlignmentLoss(temperature=dcfg.get("temperature", 1.))
        criterion_decorr = DecorrelationLoss()
        criterion_rec_gb = GranularReconstructionLoss()
    w_align = dcfg.get("align_weight", 1.)
    w_decorr = dcfg.get("decorr_weight", 0.1)
    w_rec_gb = dcfg.get("rec_weight", 10.)

    result = {
        "epoch": [],
        "loss_con": [],
        "loss_rec": [],
        "loss_align": [],
        "loss_decorr": [],
        "loss_rec_gb": [],
        "ACC": [],
        "NMI": [],
        "PUR": [],
        "sh": [],
        "ch": [],
        "db": []
    }

    for epoch in range(ds_config["epochs"]):
        loss_con_avg = 0
        loss_rec_avg = 0
        loss_align_avg = 0
        loss_decorr_avg = 0
        loss_rec_gb_avg = 0
        mv_aes.train()
        if use_disentangle:
            disentangler.train()
        for bid, (x, y) in enumerate(dataloader):
            hs, x_rs = mv_aes(x)
            # 重建损失
            loss_rec = torch.tensor(0., device=ds_config["device"])
            for v in range(mv_dataset.num_view):
                loss_rec += criterion_rec(x[v], x_rs[v])
            # 对本批次的表示构建粒球（p=1 时每个样本即一个粒球）
            mv_gblist = MVGBList(hs, y, ds_config["p"])
            if ds_config["p"] > 1:
                # 计算多视图粒球对比损失
                loss_con = criterion_gra(mv_gblist)
            else:
                loss_con, _, _ = criterion_ins(hs)
            loss = loss_con * weights[0] + loss_rec * weights[1]
            loss_con_avg += loss_con.item()
            loss_rec_avg += loss_rec.item()
            if use_disentangle:
                # 粒球级共享—互补信息解耦及三项约束
                qs = [gblist.get_enhanced_centers() for gblist in mv_gblist]
                zs, zc, q_recs = disentangler(qs)
                loss_align = criterion_align(zs, mv_gblist)
                loss_decorr = criterion_decorr(zs, zc)
                loss_rec_gb = criterion_rec_gb(qs, q_recs)
                loss = (loss + w_align * loss_align + w_decorr * loss_decorr
                        + w_rec_gb * loss_rec_gb)
                loss_align_avg += loss_align.item()
                loss_decorr_avg += loss_decorr.item()
                loss_rec_gb_avg += loss_rec_gb.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        num_batches = len(dataloader)
        loss_con_avg /= num_batches
        loss_rec_avg /= num_batches
        if use_disentangle:
            loss_align_avg /= num_batches
            loss_decorr_avg /= num_batches
            loss_rec_gb_avg /= num_batches
        scheduler.step()
        mv_aes.eval()
        if use_disentangle:
            disentangler.eval()
        with torch.no_grad():
            hs, _ = mv_aes(mv_dataset.data)
            if use_disentangle:
                # 聚类使用跨视图共享表示（各视图 z_s 的平均）
                qs = [sample_level_q(h, dcfg.get("eval_knn", 6)) for h in hs]
                zs, _, _ = disentangler(qs)
                hs = torch.stack(zs, dim=0).mean(0).detach().cpu().numpy()
            else:
                hs = torch.stack(hs, dim=0).mean(0).detach().cpu().numpy()
            # k_means
            y_pred = kmeans.fit_predict(hs)
            y_true = mv_dataset.labels.cpu().numpy()
            acc, nmi, pur = cluster_metric(y_true, y_pred)
            acc, nmi, pur = round(acc, 4) * 100, round(nmi, 4) * 100, round(pur, 4) * 100
            sh = silhouette_score(hs, y_pred, metric='euclidean')
            ch = calinski_harabasz_score(hs, y_pred)
            db = davies_bouldin_score(hs, y_pred)

            print(f"epoch {epoch + 1}, loss_con {round(loss_con_avg, 4):.4f}, loss_rec: {round(loss_rec_avg, 4):.4f}, "
                  f"loss_align {round(loss_align_avg, 4):.4f}, loss_decorr {round(loss_decorr_avg, 4):.4f}, "
                  f"loss_rec_gb {round(loss_rec_gb_avg, 4):.4f}, "
                  f"acc {acc:.2f}%, nmi {nmi:.2f}%, pur {pur:.2f}%, sh {sh}, ch {ch}, db {db}")
            result["epoch"].append(epoch)
            result["loss_con"].append(loss_con_avg)
            result["loss_rec"].append(loss_rec_avg)
            result["loss_align"].append(loss_align_avg)
            result["loss_decorr"].append(loss_decorr_avg)
            result["loss_rec_gb"].append(loss_rec_gb_avg)
            result["ACC"].append(acc)
            result["NMI"].append(nmi)
            result["PUR"].append(pur)
            result["sh"].append(sh)
            result["ch"].append(ch)
            result["db"].append(db)

    return result


def run():
    # 读取命令行参数
    parser = argparse.ArgumentParser(description="Command Line Params")
    parser.add_argument("--dataset", type=str, default="Caltech101-20", help="Dataset used for Training.")
    parser.add_argument("--global_config", type=str, default="./config/granular_config/global.json", help="The path of global config files.")
    args = parser.parse_args()
    # run_on_setting(args)
    # 参数搜索
    latent_dim = [32, 64, 128, 256] # 8, 16, 32, 64,
    p = list(range(1, 17)) # 1, 2,
    learning_rate = [1e-2, 1e-4]
    batch_size = [128, 256, -1]
    normalize = [True, False]
    parameter_iter = product(latent_dim, p, learning_rate, normalize, batch_size)
    dataset = args.dataset
    save_path = "./result/" + dataset + ".dat"
    f = open(save_path, "w")
    for latent_dim, p, learning_rate, normalize, batch_size in parameter_iter:
        try:
            result = run_on_setting(args, batch_size=batch_size,  latent_dim=latent_dim, p=p, learning_rate=learning_rate, normalize=normalize, dataset=dataset)
            # 需要记录过程中的最佳实验结果和最终实验结果，
            best_epoch = np.argmax(result["ACC"])
            best_result = {
                "epoch": best_epoch,
                "ACC": result["ACC"][best_epoch],
                "NMI": result["NMI"][best_epoch],
                "PUR": result["PUR"][best_epoch],
                "sh": result["sh"][best_epoch],
                "ch": result["ch"][best_epoch],
                "db": result["db"][best_epoch]
            }
            final_result = {
                "epoch": result["epoch"][-1],
                "ACC": result["ACC"][-1],
                "NMI": result["NMI"][-1],
                "PUR": result["PUR"][-1],
                "sh": result["sh"][-1],
                "ch": result["ch"][-1],
                "db": result["db"][-1]
            }
            print(f"latent_dim={latent_dim}, p={p}, learning_rate={learning_rate}, normalize={normalize}, batch_size={batch_size}, best_result={best_result}, final_result={final_result}")
            # 将结果记录到文件
            f.write(f"latent_dim={latent_dim}, p={p}, learning_rate={learning_rate}, normalize={normalize}, batch_size={batch_size}, best_result={best_result}, final_result={final_result}\n")
        except Exception as e:
            print(f"latent_dim={latent_dim}, p={p}, learning_rate={learning_rate}, normalize={normalize}, batch_size={batch_size}, This setting get something wrong.\n")
            f.write(f"latent_dim={latent_dim}, p={p}, learning_rate={learning_rate}, normalize={normalize}, batch_size={batch_size}, This setting get something wrong.\n")
        f.flush()
    f.close()



if __name__ == "__main__":
    run()







