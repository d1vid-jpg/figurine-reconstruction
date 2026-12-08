# 实拍手办 3DGS 复现

使用归档的 119 张已注册原图、相机位姿、掩膜、稠密点云和 U²-Net 权重，重新训练普通、高清和自适应三个版本的 3D Gaussian Splatting。本流程从已有联合重建结果开始。可用[全量联合重建入口](JOINT.md)从 137 张照片重新估计位姿、点云和网格。

## Windows CUDA 环境

验证环境为 Windows x64、Python 3.11.17、RTX 5060、NVIDIA 驱动 610.88。请在仓库根目录执行以下 PowerShell 命令。

```powershell
conda create -n figurine-repro python=3.11.17 pip -y
conda activate figurine-repro
python -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r .\experiments\figurine-3dgs\requirements.txt
```

## 准备输入并运行

从实验数据持有者处获取 `figurine-reproduction-inputs.zip`，解压到 `data/figurine-inputs`。文件名和 SHA-256 见 [输入清单](input-sha256.json)，照片保留原始文件名。

```text
data/figurine-inputs/
  photos/                            # 119 张 JPEG
  outputs/figurine-joint-poses.csv
  outputs/figurine-joint-dense.ply
  outputs/figurine-masks.zip
  work/u2netp.onnx
```

```powershell
$inputs = ".\data\figurine-inputs"
$entry = ".\experiments\figurine-3dgs\reproduce.py"
python $entry --photos "$inputs\photos" --assets "$inputs"
python $entry --photos "$inputs\photos" --assets "$inputs" --run-dir .\runs\figurine
```

第一条 Python 命令只校验输入。完整运行使用一个新目录，可追加 `--smoke` 将各训练阶段缩短为两步，并各导出一张预览。

普通版训练 2,200 步并细化 1,700 步，按五个留出视角的平均前景 PSNR 选择检查点。高清版以该检查点为初值训练 2,400 步，自适应版以高清检查点为初值训练 1,450 步。训练使用 114 张照片，五张留出图如下。

- `IMG20261127164047.jpg`
- `IMG20261127164334.jpg`
- `IMG20261127164906.jpg`
- `IMG20261128155136.jpg`
- `IMG20261128155344.jpg`

运行目录下的 `outputs/` 保存三组 PLY、预览图与可直接打开的 HTML 查看器。`work/` 保存阶段日志、训练检查点和 PSNR。程序会核对每个 PLY 的顶点数据长度，并逐帧解码 HTML 查看器中的图像进行校验。GPU 并行计算和驱动差异可能造成数值差异。仓库随附的公开模型按原有 SHA-256 单独校验。
可从 119 组归档相机位姿[重新计算稠密点云并用它初始化训练](JOINT.md#用归档位姿重建-119-个视角)。
