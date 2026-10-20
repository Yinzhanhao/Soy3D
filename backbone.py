import numpy as np
import pandas as pd
import warnings
from scipy.spatial import cKDTree
import spateo as st
import scanpy as sc
from joblib import Parallel, delayed
import anndata
from tqdm import tqdm

adata = sc.read_h5ad('/data/work/new_backbone/cortex/adata_tip_Endodermis.h5ad')

backbone_nodes = np.array([
    [551.72050023, 1453.76699550, 36.75059093],
    [549.85777237, 1437.52757214, 32.47485595],
    [545.78936194, 1428.87482025, 31.72489943],
    [540.73275552, 1420.75487877, 31.12859544],
    [533.68033500, 1414.32978758, 30.99096975],
    [524.94680306, 1410.46987885, 31.66844396],
    [515.72118811, 1408.05911699, 32.72837822],
    [506.39976449, 1406.07459326, 33.86052388],
    [497.03182024, 1404.29001394, 34.93989159],
    [487.61280491, 1402.70805759, 35.88095363],
    [478.14230505, 1401.32859623, 36.59470485],
    [468.62671061, 1400.14821533, 36.99297003],
    [459.08113826, 1399.15973835, 36.99768959],
    [449.52333294, 1398.34588219, 36.69170607],
    [439.95497193, 1397.68022147, 36.35538446],
    [430.37383061, 1397.13860817, 36.27712177],
    [420.80021699, 1396.70003443, 36.75059093]
])

print(f"backbone_nodes形状：{backbone_nodes.shape}")
print(f"数据类型：{backbone_nodes.dtype}")

# 使用 cKDTree 加速（支持多线程 workers）
backbone_ckdtree = cKDTree(np.asarray(backbone_nodes))
_, ii = backbone_ckdtree.query(
np.asarray(adata.obsm["3D_align_spatial_withcluster_nonrigid"]),
k=1,
workers=-1 # 使用所有CPU
)
adata.obs["backbone"] = ii

print(f"adata 基因数: {adata.n_vars}")
print(f"adata 细胞数: {adata.n_obs}")

N_JOBS = 25 # 使用50个CPU核心
GENES_PER_BATCH = 50  # 每批次处理50个基因


def run_glm_on_gene_batch(gene_indices, adata_ref, batch_id):
    """
    单批次运行GLM差异分析
    :param gene_indices: 该批次的基因索引列表
    :param adata_ref: 原始AnnData对象
    :param batch_id: 批次ID（用于日志追踪）
    :return: 包含批次结果/状态的字典
    """
    # 提取当前批次的基因子集（避免修改原始数据）
    adata_sub = adata_ref[:, gene_indices].copy()

    try:
        # 运行Spateo的GLM差异分析
        st.tl.glm_degs(
            adata=adata_sub,
            fullModelFormulaStr='~cr(backbone, df=3)',  # 基于backbone的光滑样条模型
            key_added="glm_degs",
            qval_threshold=0.05,  # 校正后P值阈值
            llf_threshold=-1000    # 对数似然比阈值
        )

        # 提取该批次的分析结果
        batch_result = adata_sub.uns["glm_degs"]["glm_result"]

        # 清理内存
        del adata_sub

        return {
            'batch_id': batch_id,
            'genes': gene_indices,
            'result': batch_result,
            'status': 'success'
        }

    except Exception as e:
        # 捕获并记录错误信息
        print(f"❌ 批次 {batch_id} 执行失败: {str(e)}")
        return {
            'batch_id': batch_id,
            'genes': gene_indices,
            'result': None,
            'status': 'failed',
            'error': str(e)
        }


def parallel_glm_degs(adata, n_jobs=30, genes_per_batch=50):
    """
    并行执行所有基因的GLM差异分析
    :param adata: 输入AnnData对象
    :param n_jobs: 并行进程数
    :param genes_per_batch: 每批次处理的基因数
    :return: 合并后的GLM分析结果DataFrame
    """
    # 获取所有基因的索引
    n_genes = adata.n_vars
    all_gene_indices = list(range(n_genes))

    # 拆分基因索引为多个批次
    gene_batches = [
        all_gene_indices[i:i + genes_per_batch]
        for i in range(0, n_genes, genes_per_batch)
    ]
    n_batches = len(gene_batches)

    # 打印批次信息
    print("\n===== 并行任务配置 =====")
    print(f"总基因数: {n_genes}")
    print(f"每批次基因数: {genes_per_batch}")
    print(f"总批次数: {n_batches}")
    print(f"并行进程数: {n_jobs}")
    print("开始并行处理...\n")

    # 并行执行所有批次
    batch_results = Parallel(
        n_jobs=n_jobs,
        backend='loky',  # 稳定的多进程后端（推荐）
        verbose=10,      # 显示详细进度
        batch_size=1     # 每次调度1个批次
    )(
        delayed(run_glm_on_gene_batch)(
            gene_batch,
            adata,
            batch_idx
        ) for batch_idx, gene_batch in enumerate(gene_batches)
    )

    # 分离成功/失败的批次
    successful_results = []
    failed_batches = []
    for res in batch_results:
        if res['status'] == 'success':
            successful_results.append(res['result'])
        else:
            failed_batches.append(res)

    # 打印任务完成情况
    print("\n===== 并行任务完成 =====")
    print(f"成功批次: {len(successful_results)}/{n_batches}")
    if failed_batches:
        print(f"失败批次: {len(failed_batches)}")
        for fb in failed_batches:
            print(f" - 批次 {fb['batch_id']}: {fb.get('error', '未知错误')}")

    # 合并所有成功批次的结果
    if successful_results:
        combined_result = pd.concat(successful_results, axis=0)
        # 去重（保留第一个重复项）
        combined_result = combined_result[~combined_result.index.duplicated(keep='first')]
        print(f"合并后有效基因数: {len(combined_result)}")
        return combined_result
    else:
        raise RuntimeError("❌ 所有批次均执行失败，请检查代码/数据！")


# 执行并行GLM分析
glm_result_df = parallel_glm_degs(
    adata=adata,
    n_jobs=N_JOBS,
    genes_per_batch=GENES_PER_BATCH
)

# ===================== 结果保存 =====================
# 将结果存入adata.uns
adata.uns["glm_degs"] = {"glm_result": glm_result_df}

# 打印结果预览
print("\n===== GLM分析结果预览 =====")
print(glm_result_df.head())
print(f"\n最终结果形状: {glm_result_df.shape}")

# 保存AnnData对象（包含GLM结果）
adata.write_h5ad("/data/work/new_backbone/cortex/adata_tip_with_glm_degs_17_0.1_0.01.h5ad",
    compression="gzip")
# 保存CSV格式结果（便于后续分析）
glm_result_df.to_csv("/data/work/new_backbone/cortex/adata_tip_with_glm_degs_17_0.1_0.01.csv", index=True)

# 最终提示
print("\n✅ 分析完成！结果已保存至：")
print(f" - H5AD文件: /data/work/tip_endodermis_pattern/amn_adata_with_glm_degs_20_0.1_0.01.h5ad")
print(f" - CSV文件: /data/work/tip_endodermis_pattern/amn_glm_result_20_0.1_0.01.csv")
print(f" - 并行使用核心数: {N_JOBS}")