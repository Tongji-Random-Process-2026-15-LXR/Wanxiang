# 天气状态与次日光伏功率预测

同济大学计算机科学与技术学院 · 《随机过程》期末作业

刘嘉为（2452059）、熊凌翔（2459321）、冉卫贤（2451750）

[小组组织 Tongji-Random-Process-2026-15-LXR](https://github.com/Tongji-Random-Process-2026-15-LXR) · [课程 Fork 仓库](https://github.com/Tongji-Random-Process-2026-15-LXR/Wanxiang)

研究问题是，已知次日气象预报后，昨日的天气状态还能否帮助预测光伏功率？前两题在 PVOD 的单个场站复现滚动评测并解释误差。第三题在课程模拟场站上，用历史观测估计状态转移概率，对预报相似日加权，预测全天 96 个点。

- 报告提供 [PDF 阅读版](report/随机过程期末实验报告.pdf) 与 [Word 可编辑版](report/随机过程期末实验报告.docx)。
- 课堂材料包括 [汇报 PPT](presentation/天气状态与次日光伏功率预测.pptx) 和 [PDF 放映版](presentation/课堂汇报放映版.pdf)。
- 第三题评测入口见 [task3 说明](task3/README.md)，只需 NumPy 与 pandas。教师提供的 [run.py](task3/run.py) 保持原样。

## 快速自测第三题

以下命令从本 README 所在的 `course_project` 目录开始。使用本仓库或作业提交包时，请将教师发放的学生包中的 `train.csv` 原样放入 `task3/`。安装依赖后，计算过程无需联网或 API 密钥。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r task3/requirements.txt
cd task3
python run.py
cd ..
```

Windows PowerShell 可用 `py -3.12 -m venv .venv` 和 `.\.venv\Scripts\Activate.ps1` 创建、激活环境。若已经激活下述完整环境，可跳过建环境和安装步骤。

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.7391%
```

这里的第二行对应 [本组实现](task3/solution.py)。[原版模型](task3/original.py) 在相同窗口的 nMAE 为 1.8383%。三站平均相对下降约 5.40%，其中 A、B 站改善，C 站误差上升。12 月只有 12 个公开自测样本，正式盲测由课程组另行完成。

## 复现全部实验

### 数据和目录

[明月·万象源码](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8) 使用路线 B，版本为 `065315cc5542dcdc6963332a47c5f21e691dbae8`。原始 PVOD 数据位置为 `packages/energy-expert/dataset/PVOD/station00.csv`。第一、二题直接从该版本目录导入代码，不用改动上游项目或安装它的全部可选模型。

仓库已含前两题使用的示例。独立解压提交包后，可将上游目录放在作业目录旁。程序自动识别以下两种布局。

```text
独立解压目录/                       小组 Fork 根目录/
├── Wanxiang/                    ├── packages/
│   └── packages/                │   └── energy-expert/
│       └── energy-expert/       └── course_project/
└── course_project/                  ├── run_all.py
    ├── run_all.py                   └── task3/train.csv
    └── task3/train.csv
```

如果只取得了作业子目录，可将 [指定版本源码包](https://github.com/SLAI-wanxiang-automl/Wanxiang/archive/065315cc5542dcdc6963332a47c5f21e691dbae8.zip) 解压，在终端用 `export WANXIANG_ROOT="/实际路径/Wanxiang"` 指向包含 `packages` 的根目录。PowerShell 用 `$env:WANXIANG_ROOT="D:\实际路径\Wanxiang"`。已配置的环境变量优先于以上两个默认目录。

课程模拟数据有 105,120 行。PVOD 原始数据有 28,896 行。两套数据分别计分，不能直接比较两者的误差数值。上游样例数据的使用范围见其 `dataset/PVOD/README.md`。课程学生包原始训练文件由课程组提供，不纳入 Git 跟踪。

### 环境与运行顺序

实测环境为 macOS arm64 和 Python 3.12.16。先激活前述虚拟环境，在 `course_project` 下执行下列命令。完整运行会重写 `results/` 和 `figures/` 内的实验输出，报告与幻灯片保持不变。

```bash
python -m pip install -r requirements.txt
python -m pip check
python run_all.py
```

直接依赖见 [requirements.txt](requirements.txt)。同架构的 macOS 也可改用 [全部依赖版本](requirements-macos-arm64.txt) 安装。LightGBM 需要 OpenMP 运行库，入口会在 macOS 上查找 scikit-learn 随附的 `libomp.dylib`。若系统没有可用的 OpenMP，请安装与 Python 架构匹配的运行库。重绘中文图表需要冬青黑体简体中文、微软雅黑或 Noto Sans CJK SC 等中文字体。讲台电脑字体不同可直接用放映版 PDF。

| 顺序 | 脚本 | 可核对的输出 |
| --- | --- | --- |
| 1 | `task1/run_pvod.py` 调用官方示例 | [验证分数](results/q1/validation_scores.csv)、[测试分数](results/q1/test_comparison_scores.csv)、[数据边界与参数](results/q1/selection.json) |
| 2 | `task2/compare.py` 与 `task2/scenarios.py` | [场景阈值](results/q2/cutoffs.csv)、[分组误差](results/q2/scenes.csv)、[各窗误差](results/q2/windows.csv)、[零辐照时段](results/q2/dark.csv) |
| 3 | 在临时目录以原版模型运行原始评测脚本 | [原版自测](results/original.txt) |
| 4 | `task3/bandwidth.py` 与 `task3/evaluate.py` | [27 组带宽](results/q3/bandwidth.csv)、[492 个场站日](results/q3/rolling.csv)、[公开样本](results/q3/public.csv) |
| 5 | `task3/diagnose.py` | [分站复核](results/q3/check_site.csv)、[分状态复核](results/q3/check_states.csv)、[配对区间](results/q3/paired.csv) |
| 6 | `task3/run.py` 与 `task3/checks.py` | [当前自测](results/current.txt)、[接口检查](results/interface.txt) |
| 7 | `plot_results.py` | [报告插图](figures/) 以文件编号区分，图 1 对应 07，其余图按 01 到 06 排列 |

### 关键设置与结果

第一题用下列官方示例参数，入口脚本同时设置模块路径和输出目录。在 `packages/energy-expert` 下手工运行时，应把当前目录加入 `PYTHONPATH`。

```bash
python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot
```

1. 第一题保留断点后连续的 15,802 点。按时间顺序切成 9,481、3,160 和 3,161 点，验证和测试各有 32 个完整窗口。AutoRidge 和 SeasonalNaive 的测试 MAE 分别为 0.3504 和 0.3727。表中另有上游自动生成的集成结果，报告只对比指定单模型。
2. 第二题在相同窗口上增加 AutoRandomForest 和 AutoLGBM，保留全部四种方法。按 96 个时点的实测总辐照度与前日同期的平均绝对差分组。训练段三分位切点约为 29.9167 和 51.1979。测试分组只用于事后诊断，场景标签不进入预测。程序还核对前两题共享模型的逐点预测。
3. 第三题按日期向前扩展训练区间。四个时段中，前两段选带宽，后两段用 246 个场站日复核。原始岭回归与完整方案的复核 nMAE 为 2.8203% 和 2.1372%。仅将本站长期频率换成昨日转移概率的平均降幅为 0.0588 个百分点，配对区间包含零。不能把全部改进归因于状态转移。
4. 树模型、绘图抽样及 5,000 次循环区块重采样的随机种子为 42，MLForecast 默认调参器的种子为 0。第三题预测是确定性的。不同平台的线性代数库、线程和字体可能影响末位数值与图片排版。

### 运行提示

- 上游搜索中缺少全部可用特征的候选组合可能记为 `inf`，选型使用其余有效组合。核对最终模型可查看两题各自的 `selection.json`。
- 本机运行原版岭回归、上游集成模型和 scikit-learn 时曾出现 NumPy 矩阵乘法警告。详见[复现实验记录](results/replay.txt)。两题导出的验证与测试预测、第三题各方案的公开预测均为有限值。另用逐元素乘积求和复算原始岭回归，1,152 个公开预测值与原脚本在绝对误差 10⁻¹⁰ MW 范围内一致。若重跑遇到异常退出或非有限预测，应先核对数据及依赖，再查看出错的脚本。
- 接口检查会对公开样本倒序调用、核对模型状态和预测边界，并用留出的公开样本在临时目录模拟命令行评测。全年拟合后的跨年输入只检验接口，不产生盲测分数。
