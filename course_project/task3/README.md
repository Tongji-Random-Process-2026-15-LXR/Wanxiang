# 第三题 · 由预报波动与历史状态预测次日光伏功率

给定同一场站的七天历史和次日气象预报，模型在预测日开始前一次返回 96 个功率值。参见课程学生包中的原始说明、[近期论文与实验依据](research.md)和[报告第 6 至 14 页](../report/随机过程期末实验报告.pdf)。

## 最短运行路径

把教师学生包的 `train.csv` 放在本目录。使用 Python 3.12，按以下命令运行。正式预测不依赖其他源码、外部数据、网络或训练权重。

```bash
python -m pip install -r requirements.txt
python run.py
```

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.2708%
```

[run.py](run.py) 保持教师原样。教师程序只显示前日同期法和当前方案，其他列来自对相同日期的逐点重放。分数包含全天 96 个时点，先按站除以装机容量再对三站等权平均。

| 公开自测 | 前日同期 | [原始岭回归](original.py) | [旧版相似日](previous.py) | [新版三状态模型](solution.py) |
| --- | ---: | ---: | ---: | ---: |
| A 站 | 1.9538% | 1.8259% | 1.5622% | 1.3083% |
| B 站 | 2.0780% | 2.0220% | 1.5116% | 0.9074% |
| C 站 | 3.3862% | 1.6672% | 2.1435% | 1.5967% |
| 三站平均 | 2.4727% | 1.8383% | 1.7391% | **1.2708%** |

12 月 7、15、23、31 日共 12 个站日。相对旧版下降 26.93%，相对原始岭回归下降 30.87%。正式盲测由教师另行计算。

## 算法与数据边界

- `fit(train)` 只读传入的训练前缀。它联合拟合日照曲线与温度周期，估计有界变换、历史三类状态、转移概率和状态条件回归。历史类别来自实测辐照度相对日照包络的相邻差波动，0、1、2 分别表示低照、波动、高稳。三类只是可观测的代理状态。
- `predict(models, history, forecast)` 使用同站 672 行历史和 96 行次日预报。历史只用时间与实测辐照度估计状态及连续天数。次日只传场站、时间、装机容量、预报辐照度和预报温度五列。预报信号的均值、相邻波动和温度异常共同更新状态概率。
- 逐时取混合分布中位数，逆变换后按站换算功率。输出按原始行顺序返回一维 `(96,)` 数组，单位 MW，数值限制在零与装机容量之间。预测无光时输出零。不同调用间不传递测试样本信息，不更新模型。
- 最终算法没有随机步骤，不按场站或日期挑选不同模型。不同场站只使用训练得出的本站参数。所有统计量均在每个时间切分的训练数据中重新估计。

## 复现对照实验

在当前目录下使用项目的[完整依赖](../requirements.txt)。macOS 上若 LightGBM 找不到 OpenMP，建议用上层 `python run_all.py`，入口会检查 scikit-learn 的运行库。树模型只用于对照。

```bash
python -m pip install -r ../requirements.txt
python bandwidth.py
python evaluate.py
python trees.py
python diagnose.py
python checks.py
```

| 脚本 | 做什么 | 结果 |
| --- | --- | --- |
| [bandwidth.py](bandwidth.py) | 复现旧版在训练前缀为 141、189 天时的 27 组带宽选择，新版不读取此文件 | [旧版选型](../results/q3/bandwidth.csv) |
| [evaluate.py](evaluate.py) | 固定训练前缀，依次评测各方法和消融。仅在预测后计算误差 | [早期](../results/q3/early.csv)、[四段滚动](../results/q3/rolling.csv)、[公开](../results/q3/public.csv)、[逐时预测](../results/q3/predictions.csv) |
| [trees.py](trees.py) | ExtraTrees 和 LightGBM 各两种设置，随机种子 42 | [树模型逐日结果](../results/q3/trees.csv) |
| [diagnose.py](diagnose.py) | 日期配对、分站统计、7 天与 14 天循环区块抽样、八种不重叠抽样、事后诊断 | [汇总](../results/q3/summary.csv)、[配对差值](../results/q3/paired.csv)、[不重叠抽样](../results/q3/nonoverlap.csv) |
| [checks.py](checks.py) | 检查输入网格、输出边界、逆序重放、模型不变性和独立命令行调用，复算教师基线 | [接口记录](../results/interface.txt) |

短历史检查用 45、93 天训练。主要滚动回测用 141、189、237、285 天训练，每个后续 48 天块用最初 7 天做历史，再对 41 天逐日预测。前两段开发，后两段共 246 个站日复核。复核相对旧版从 2.1372% 降到 **1.8606%**，相对下降 12.94%。指定公开样本训练期为 333 天，每次间隔 8 天。全年拟合的跨年检查只验证接口。

## 输出列

| 列 | 含义 |
| --- | --- |
| `naive`、`ridge`、`previous` | 前日同期、教师原始岭回归、旧版相似日加权 |
| `physical` | 直接把辐照度和温度预报换算成功率 |
| `no_vol`、`daily` | 从状态似然移除波动量、在条件回归中去掉日内偏差 |
| `hard`、`mean` | 只选概率最大的状态、改取变换空间的混合均值 |
| `bound10`、`bound25` | 将订正量限制在当天对应时刻的包络值的 10% 或 25% 以内 |
| `weather`、`week`、`markov` | 先验分别改用本站长期比例、七日转移行平均、只用昨日的一阶转移 |
| `final` | 正式提交模型，兼顾昨日状态和连续天数，混合三类分布取中位数 |
| `extra_base`、`lgbm_base` | 树模型基础版，使用气象、形状、日历与昨日状态直接预测归一化功率 |
| `extra_signal`、`lgbm_signal` | 树模型增强版，加入联合预报信号并预测变换后的相对辐照度 |
| `p_low`、`p_var`、`p_high` | 三类天气的模型后验权重 |
| `prev`、`duration`、`state` | 昨日代理状态、从七天历史可见的连续天数、次日概率最大的代理状态 |

教师 `run.py` 的 SHA-256 为 `707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d`。学生包 `train.csv` 的 SHA-256 为 `31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a`。
