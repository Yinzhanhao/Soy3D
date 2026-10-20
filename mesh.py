import warnings
warnings.filterwarnings('ignore')
import numpy as np
import spateo as st
import scanpy as sc
import matplotlib.pyplot as plt
adata = sc.read_h5ad('/data/work/new_backbone/cortex/adata_tip_Endodermis.h5ad')
adata.uns["__type"] = "UMI"
adata
cpo = [(0.0, 1740.0, 390.0),(485.0, 1434.0, 30.0), (0, 0, 1)]
amn_pc, _ = st.tdr.construct_pc(adata=adata.copy(), spatial_key="3D_align_spatial_withcluster_nonrigid", groupby="tissue")
st.tdr.add_model_labels(model=amn_pc, labels=["Point Cloud"]*amn_pc.n_points, key_added="backbone", where="point_data",inplace=True, alphamap=0.4, colormap="gainsboro")
amn_mesh, _, _ = st.tdr.construct_surface(pc=amn_pc, alpha=0.3, cs_method="marching_cube", cs_args={"mc_scale_factor": 1.8}, smooth=8000, scale_factor=1.0)
st.tdr.add_model_labels(model=amn_mesh, labels=["Mesh"]*amn_mesh.n_cells, key_added="backbone", where="cell_data",inplace=True, alphamap=0.3, colormap="gainsboro")
amn_voxel, _ = st.tdr.voxelize_mesh(mesh=amn_mesh, voxel_pc=None, key_added="backbone", label="Voxel", color="gainsboro", smooth=300)
st.tdr.save_model(
    model=amn_pc,
    filename="/data/work/new_backbone/cortex/amn_pc_tip.vtk"  # 自定义保存路径+文件名
)
st.tdr.save_model(
    model=amn_mesh,
    filename="/data/work/new_backbone/cortex/amn_mesh_tip.vtk"  # 自定义保存路径+文件名
)
st.tdr.save_model(
    model=amn_voxel,
    filename="/data/work/new_backbone/cortex/amn_voxel_tip.vtk"  # 自定义保存路径+文件名
)