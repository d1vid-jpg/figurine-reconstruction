# 手办三维重建｜Figurine Reconstruction

用手机从多个角度拍摄手办，沿 **Photo Tourism** 的思路，通过特征匹配恢复相机位姿和稀疏结构，再扩展到彩色稠密点云、表面网格与 3D Gaussian Splatting（3DGS）。

![手办的 3DGS 渲染，深色背景下可见头发、飘带、腿部和圆形底座](assets/figurine-preview.jpg)

## 一条命令验证公开流程

使用 Python 3.12，在仓库根目录执行：

```shell
python -m pip install -r requirements-repro.txt
python reproduce_demo.py
```

脚本用固定随机种子生成 9 张有已知拍摄布局的合成图和掩膜，按两组相机目录组织，并运行 SfM、稠密点云、平面过渡和 Poisson 网格。每步都会实际执行。结果保存在 `work/reproduction-demo`，其中 `verification.json` 记录注册数、点数、网格面数和 3DGS 成品的 SHA-256。重新运行时，用 `--output work/reproduction-demo-2` 选择新目录。不同平台的数值结果可能略有差异，脚本会自动检查输出是否达到最低条件。

也可以查看 GitHub 的 **Actions → CPU reconstruction**。每次推送和 PR 都会运行同一验证，并附上点云、网格和过渡帧。合成场景用于验证代码。复跑报告中的手办实拍实验和 3DGS 训练所需数据见[复现说明](REPRODUCIBILITY.md)。

## 从 137 张实拍原图重建

[全量联合重建](experiments/figurine-3dgs/JOINT.md)提供原图校验、四个相机组、掩膜生成、联合 SfM、稠密点云和网格的一键入口。

## 复现实拍 3DGS

使用归档的 119 张已注册照片及联合位姿、掩膜、稠密点云和分割权重，可以重训普通、高清和自适应模型。输入清单、Windows CUDA 环境及运行命令见[实拍 3DGS 复现说明](experiments/figurine-3dgs/README.md)。

## 实验结果

下列结果摘自课程实验报告。两次实验采用各自的输入分辨率和视角范围。

| 实验 | 输入照片 | 注册照片 | 稀疏点 | 平均重投影误差，平差前 → 后 |
|---|---:|---:|---:|---:|
| 复跑子集 | 36 | 17 | 803 | 0.808 → 0.796 px |
| 全量联合 | 137 | 119 | 8,425 | 1.121 → 1.095 px |

全量联合实验的注册率为 **86.9%**。报告记录了 **1,172,863 个稠密点**，以及由点云生成的开放网格，含 **342,684 个顶点、666,875 个三角面**。细发丝、遮挡处和反光底座仍有缺口。重投影误差评价图像空间的拟合，实验没有标定真实尺度。

## 查看 3DGS 模型

**[打开项目的在线 3DGS 演示](https://figurine-orbit-3dgs.mobiletoast19.chatgpt.site)**

将 [figurine-3dgs-adaptive.ply](models/figurine-3dgs-adaptive.ply) 导入 [SuperSplat](https://superspl.at/editor) 或兼容的 3DGS 查看器。文件头及二进制数据已核对，包含 **70,891 个高斯基元**和 41 个浮点属性，包括球谐系数、不透明度、尺度和旋转。上图取自课程报告，展示项目的 3DGS 外观。

报告另记录了一次 **35,914 → 62,889 个基元**的训练对照。五张留出图的前景平均 PSNR 为 **17.428 → 17.589 dB**。这些评分对应报告中的对照模型。仓库附带的 70,891 基元 PLY 没有对应的留出评分。

## 运行 SfM 和稠密点云脚本

建议用 Python 3.11。在仓库根目录安装依赖：

```shell
python -m pip install -r requirements.txt
```

将自己的照片放入 `data/images`。同一镜头、相同比例和像素尺寸的照片放在同一个子目录。将掩膜放到 `data/masks` 下的同名子目录，使用与原图同尺寸的黑白 PNG。白色表示保留区域。

| 原图 | 对应掩膜 |
|---|---|
| `data/images/main/photo01.jpg` | `data/masks/main/photo01.jpg.png` |
| `data/images/wide/photo02.jpg` | `data/masks/wide/photo02.jpg.png` |

```shell
python reconstruct.py prepare --source data/images --mask-source data/masks
python reconstruct.py sparse
python reconstruct.py dense --model 0 --max-size 1200 --support 2
```

没有现成掩膜时，运行 `prepare` 时省略 `--mask-source`，然后运行 `python reconstruct.py masks`。在图形窗口中左键勾勒轮廓，右键撤销，回车保存，Esc 暂停。

`sparse` 会列出模型编号和注册数，并在 `work/sparse/<编号>/` 保存相机参数、`sparse.ply` 和 `registration.csv`。如得到多个模型，用实际覆盖最完整的编号替换 `--model 0`。稠密 PLY 写入 `work/opencv_<编号>_<分辨率>/`。在 CPU 内存受限时，可把稀疏提取设置为 `sparse --max-size 1600 --threads 1`。

## 生成表面网格

```shell
python -m pip install open3d==0.19.0
python mesh.py work/opencv_0_1200/figurine_stride3_support2.ply work/figurine-mesh.ply
```

脚本先做体素下采样、估计并统一法线方向，再进行 Poisson 重建。最后用顶点密度和到观测点的距离剔除低支撑面。输出保留顶点颜色。遮挡或反光区域仍可能出现开口。

## 生成两张照片之间的过渡

```shell
python transition.py work/opencv_0_1200/undistorted work/transition --frames 5
```

默认选共同三维点最多的一对。也可用 `--views main/old.jpg main/new.jpg` 指定两张已注册的照片。程序以共同三维点的中位位置为平面锚点，对相机做插值，将两张去畸变图重投影到同一中间视角后混合。输出的五帧适合对照 Photo Tourism 的平面代理方法。跨深度结构仍可能出现重影。

## 训练并导出新的 3DGS

在独立的 CUDA 环境按 [Nerfstudio 安装文档](https://docs.nerf.studio/quickstart/installation.html) 配置 NVIDIA 驱动、PyTorch 和 Nerfstudio 1.1.5。确保 PyTorch 与 gsplat 的 CUDA 构建支持所用显卡。激活该环境后，在仓库根目录运行：

```shell
python gaussian.py --work work --model 0 --iterations 30000 --downscale 4
```

脚本复用 `work/sparse/0` 的相机位姿和三维点，保留相机组目录结构，并生成 Splatfacto 可读取的掩膜文件名。它调用 `ns-train` 训练、调用 `ns-export` 导出 PLY，结果会放在 `work/splatfacto_<运行编号>/export/`。运行结束会打印实际文件路径。该流程用 Splatfacto 训练一个新模型，训练实现和参数与课程报告中的对照实验有差异。

## 各库在代码里的用途

| 库 | 对应代码 | 实际用途 |
|---|---|---|
| PyCOLMAP | `reconstruct.py` | 蒙版 SIFT、全量和引导匹配、跨镜头增量 SfM、导出相机参数和去畸变图像 |
| OpenCV | `photos.py`、`dense.py` | 掩膜编辑和图像重映射、极线校正、StereoSGBM、视差一致性检查 |
| NumPy | `reconstruct.py`、`dense.py`、`mesh.py` | 投影与坐标变换、点筛选、体素融合和 PLY 二进制数据写入 |
| Open3D | `mesh.py` | 体素下采样、法线估计、Poisson 曲面重建和弱支撑面过滤 |
| PyCOLMAP / OpenCV | `transition.py` | 查询共享三维轨迹、插值相机位姿并做平面单应变换 |
| Nerfstudio / gsplat | `gaussian.py` | 复用 COLMAP 模型，调用 Splatfacto 的 CUDA 训练及 3DGS PLY 导出 |
| SuperSplat | 在线演示 | 实时加载和旋转查看已训练的 Gaussian PLY |

## 方法与复现范围

- **稀疏重建**采用有掩膜的 SIFT、全量配对、引导匹配和增量 SfM。各镜头组共享组内内参。
- **稠密重建**复用相机位姿，先去畸变并对齐掩膜，再做双目校正、StereoSGBM 和左右一致性检查。用稀疏结构约束空间范围，并按体素融合多个照片对的彩色点。
- 仓库提供可用自有照片运行的 SfM、CPU 稠密流程、网格和 3DGS 入口，以及可直接查看的 3DGS 导出。课程报告中的原始照片、相机数据库、全量稠密点云和网格需从实验归档另行获取。仓库提供实拍 3DGS 的原始训练和导出代码。
- 自动验证覆盖从合成照片到稠密点云、过渡帧和网格，并查验随附 3DGS 文件。实拍 3DGS 的 CUDA 训练由归档输入驱动，相关环境与验收条件见[实拍 3DGS 复现说明](experiments/figurine-3dgs/README.md)。

## 参考资料

- Snavely、Seitz、Szeliski，*Photo Tourism: Exploring Photo Collections in 3D*（2006）。[论文与项目](https://phototour.cs.washington.edu/)
- Schönberger、Frahm，*Structure-from-Motion Revisited*（2016）。[COLMAP 文档](https://colmap.github.io/)
- Kerbl 等，*3D Gaussian Splatting for Real-Time Radiance Field Rendering*（2023）。[论文与项目](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
