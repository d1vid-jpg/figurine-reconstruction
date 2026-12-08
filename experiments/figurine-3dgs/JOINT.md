# 137 张实拍原图的联合重建

该入口从全部 137 张原图重新估计相机位姿，重算稠密点云和 Poisson 网格。它采用仓库的 PyCOLMAP 和 OpenCV 实现，以及本次确定的参数。历史报告所用的 COLMAP 数据库、原始特征轨迹和稠密融合参数仍缺失，生成的模型与历史归档可以对照。

## 输入与运行

从实验数据持有者处获取 `figurine-joint-137-inputs.zip`，解压到仓库的 `data/figurine-joint-137`。联合重建只读取 `photos/` 下的 137 张 JPEG、`outputs/figurine-masks.zip` 和 `work/u2netp.onnx`。同一输入包也包含[历史 3DGS 重训](README.md)所需的归档位姿和稠密点云。两份清单为 [137 张原图](joint-inputs.json)和[归档辅助文件](input-sha256.json)。

在仓库根目录用 Windows PowerShell 运行。此流程使用 CPU，无需安装 PyTorch。

```powershell
conda create -n figurine-joint python=3.11.17 pip -y
conda activate figurine-joint
python -m pip install -r .\experiments\figurine-3dgs\requirements-joint.txt
$inputs = ".\data\figurine-joint-137"
$entry = ".\experiments\figurine-3dgs\reproduce_joint.py"
python $entry --photos "$inputs\photos" --assets "$inputs"
python $entry --photos "$inputs\photos" --assets "$inputs" --run-dir .\runs\joint-137
```

省略 `--run-dir` 时只校验输入。重跑时指定一个新的输出目录。原始 JPEG 保留拍摄元数据，输入包和运行目录应按原始照片的访问范围保管。

## 参数与验收

- 根据归档清单把照片分成主摄竖幅（59 张）、主摄横幅（48 张）、广角竖幅（28 张）和广角横幅（2 张）四组。采用 80 张归档掩膜，其余 57 张用 U²-Net 自动生成。每个掩膜和原图尺寸一致。
- SIFT 长边为 2,400 px，首个 octave 为 −1，峰值阈值为 0.002。四组各自共享 SIMPLE_RADIAL 内参，使用全量和引导匹配，设随机种子为 207，默认 8 线程。低重叠配置使用至少 10 个匹配、初始化至少 36 个内点与 6° 三角化角，新图注册至少 12 个内点和 12% 内点比例，单图最多尝试 6 次。选注册照片最多的模型，注册数相同时比较稀疏点数。
- 以 1,200 px 图像做立体匹配，每视角优先选 4 个邻居，视差搜索宽度为 256，每 2 像素采一个点，融合体素要求至少来自 2 对图像。最后以深度 8 生成 Poisson 网格。
- `verification.json` 记录注册视角、相机组、稀疏点数、平均重投影误差、稠密点数、网格面数和库版本。稠密点云和网格需包含顶点颜色和有效坐标。各阶段日志与 COLMAP 二进制模型保存在运行目录。

## Windows 实跑结果

| 指标 | 本流程 | 历史报告 |
|---|---:|---:|
| 输入照片 | 137 | 137 |
| 最大模型注册照片 | 99 | 119 |
| 稀疏点 | 13,750 | 8,425 |
| 平均重投影误差 | 1.093 px | 1.095 px |
| 稠密点 | 16,877 | 1,172,863 |
| 网格三角面 | 91,236 | 666,875 |

本次按新参数完成重建，119 张注册及历史稠密点数仍是归档结果。多线程注册及软件环境可能影响注册数量，重跑以新生成的 `verification.json` 为准。

如果需要基于重新求解的位姿训练新模型，可在已有 CUDA Nerfstudio 环境中将运行目录的 `work` 和 `verification.json` 中的 `model_index` 传给根目录的 `gaussian.py`。该入口使用 Splatfacto。复跑历史普通、高清和自适应 3DGS 时，按[归档输入训练说明](README.md)使用固定的 119 张注册照片、历史位姿和历史稠密点云。