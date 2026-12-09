# F4 包裹何时到？软决策树时效承诺

SHEIN AI 创新挑战赛 · 全球智能履约赛道

在包裹流入仓库时，预测从付款到签收的承诺总时长。软决策树估计流入后的剩余时效分布，服务商校准将分布转换为兼顾承诺速度、准时率和严重晚到风险的小时数。赛题约束、数据证据和模型迭代见 [官方答疑与方案取舍](reports/official-notes.md)。

## 环境依赖

复现实验使用 Python 3.10、PyTorch 2.4.1+cu121、NumPy 2.2.6、pandas 2.3.3 和 NVIDIA RTX 2080 Ti。下列命令适用于 Linux。首次运行会从两份官方 CSV 建立约 603 MiB 的数组缓存。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

在 CPU 环境中，PyTorch 安装命令使用 `--index-url https://download.pytorch.org/whl/cpu`，运行时指定 `--device cpu`。可用的安装包见 [PyTorch 2.4.1 安装说明](https://pytorch.org/get-started/previous-versions/#v241)。

## 准备数据

从比赛官网取得 F4 资料包并解压。将 `F4_PACK` 设为解压后的资料包路径，保留两个原始 CSV 的文件名和记录顺序。

```bash
F4_PACK="/path/to/F4_包裹何时到_资料包"
DATA_DIR="$F4_PACK/data"
```

| 文件 | 数据行数 | 用途 |
| --- | ---: | --- |
| `train_202608_0920.csv` | 5,267,074 | 监督拟合、留出校准和本地回测 |
| `test_202609.csv` | 911,415 | 正式预测 |

也可放进仓库根目录的 `data/`，此时可省略 `--data-dir`。预处理随训练或推理自动运行，缓存按输入 CSV 的 SHA-256 复用。内置权重按原始文件指纹核对题包版本及行序。官方数据和运行产物由 `.gitignore` 排除。 [原始文件指纹](reports/reference.json)

## 训练模型

在仓库根目录执行。默认按种子 371、8 轮、批大小 8,192 训练三个本地窗口和正式窗口。每个窗口保存主模型与独立的留出校准模型。

```bash
python main.py train --data-dir "$DATA_DIR" --device cuda:0
```

当数据位于默认的 `data/` 时，`python main.py` 会自动选择可用设备并执行同一流程。加上 `--folds early late` 可仅复训两个主回测窗，加上 `--folds official` 可仅训练并导出正式预测。新权重保存在 `outputs/train/checkpoints/`。缓存就绪后，RTX 2080 Ti 的四窗训练、推理和导出耗时累计约 11 分 17 秒。

## 用原权重复现

仓库提供四个窗口的原训练权重和对应校准权重。此命令重新生成逐件分位数、承诺、回测指标和正式预测 CSV。

```bash
python main.py predict --data-dir "$DATA_DIR" --device cuda:0
```

指定 `--device cpu` 可在 CPU 上复现。使用自行训练的权重时，追加 `--weights-dir outputs/train/checkpoints`。只生成正式预测时，追加 `--folds official`。

## 结果与核验

训练结果位于 `outputs/train/`，权重复现结果位于 `outputs/predict/`。

| 产物 | 内容 |
| --- | --- |
| `metrics.json` | 逐窗 A、B、均值偏差、分组罚分、服务商表现、冷启动切片、样本量与参考分差 |
| `early/`、`late/`、`aug/` | 每个窗口的 `truth.csv` 和 `prediction.csv`，供题包评分脚本读取 |
| `submission.csv` | 正式预测的 `pkg_no,pred_hours` 两列，按原测试 CSV 顺序输出 |

用题包自带的评分脚本复算三个本地窗口。

```bash
for fold in early late aug; do
  python "$F4_PACK/tools/score.py" \
    --truth "outputs/predict/$fold/truth.csv" \
    --pred "outputs/predict/$fold/prediction.csv"
done
```

| 本地付款窗口 | 验证包裹 | 严格 A | 标准 B | 准时罚分 | 严重晚到罚分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 09/03–09/11 | 899,162 | 74.8103 | 71.6189 | 0.0000 | 3.1914 |
| 09/12–09/20 | 904,093 | 79.1464 | 69.1271 | 0.0000 | 10.0193 |
| 08/25–09/02（辅助） | 797,033 | 82.6574 | 77.8443 | 0.0000 | 4.8131 |

两个主窗平均严格 A 为 **76.9784**。原正式预测共 **911,415** 行，平均承诺 **239.6446 小时**。评分榜的正式 A、B 由主办方持有真值后计算。

原始 CSV 预处理实测约 3 分钟。RTX 2080 Ti 从头复训四个窗口，八个模型的参数张量均与对应原权重一致。复训和原权重推理生成的正式 CSV 均与原实验文件的 SHA-256 一致。

缓存就绪后，Xeon Gold 6145 用 4 个 CPU 线程加载原权重跑四个窗口约 2 分 36 秒。三个回测窗的官方 CLI 分数均与表中数值一致。CPU 正式预测与原 GPU CSV 的逐件平均绝对差约 0.00013 小时，最大约 0.096 小时。设备、精度和底层库会影响分位数舍入及离散补时的选择。

## 代码结构

```text
F4-SoftTree-ETA/
├── main.py              # 预处理、训练与复现入口
├── process/
│   ├── prepare.py      # 从官方 CSV 生成缓存
│   └── evaluate.py     # 本地评分和预测导出
├── utils/
│   ├── config.py       # 窗口、字段和训练配置
│   ├── data.py         # 可见标签切分和流入时特征
│   ├── network.py      # 软决策树和时效分布头
│   ├── training.py     # 拟合、权重保存与推理
│   └── calibration.py  # 服务商补时和新线路回退
├── checkpoints/        # 原模型和校准模型权重
├── reports/            # 官方要点和原实验参考指标
└── requirements.txt
```

## 参考

训练入口、`process/`、`utils/` 和 README 的组织方式参考 [Yasoz/DiffTraj](https://github.com/Yasoz/DiffTraj)。赛题规则来自官方 F4 资料包和《SHEIN AI 创新挑战赛答疑纪要·履约赛道》。
