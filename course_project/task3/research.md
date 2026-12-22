# 第三题的研究依据与验证记录

截至 2026 年 12 月 23 日，选取 8 项与课题直接相关的研究，其中 7 项发表于 2026 年或于当年公开，包含一份 12 月的预印本。检索方向包括日前光伏预测、数值天气预报（NWP）辐照度订正、天气状态概率、持续时间与有界预测。优先检查出版方题录和摘要、可取得的全文及 arXiv 原始记录。这里按任务相关性选文，未做系统综述。

**要检验的问题**是，预报日平均光照水平相近，能否根据预报曲线的短时波动区分低照、波动和高稳三类天气？给定预报后，昨日状态及其持续时间能否进一步降低次日功率误差？

## 从近期论文到可检验的对照

| 论文 | 原研究的做法 | 在本题中怎样使用 |
| --- | --- | --- |
| [Dou 等，2025](https://doi.org/10.1016/j.renene.2025.122638) | 在多变量气象预报中筛选短序列模式，用专家混合选择信息。 | 将预报相似日模型保留为旧版基准。新版以三类天气的概率组合三条条件分布，没有复刻论文的片段筛选网络。 |
| [Zhang 等，2026](https://doi.org/10.26599/PEF.2026.9650021) | 先识别天气转变趋势，再分阶段订正辐照度。 | 将全天水平和时段偏差分开。移除日内偏差项，比较同一日期上的误差。 |
| [Abdellatif 等，2026](https://doi.org/10.1007/s00477-026-03216-z) | 用太阳几何和软天气状态描述过渡天气，结合树模型估计功率。 | 用训练期日出、日落估计几何轮廓。比较只选最可能类别和混合状态分布。未使用教师隐状态标签。 |
| [Jing 等，2026 年 12 月卷](https://doi.org/10.1016/j.egyai.2026.100887) | 将形状先验放入流匹配模型，把小时预报细化为 15 分钟轨迹。 | 课程数据已是 15 分钟粒度。只借鉴形状约束，先去除确定性的日照轮廓。 |
| [Siwek，2026 年 12 月 1 日预印本](https://arxiv.org/abs/2612.01749) | 将零功率与正功率分开建模，对有界正值做 logit 变换，并用扩散模型描述条件分布。 | 预报无光时输出零。将有界变换用于日照信号，后续用条件正态混合，无需扩散采样。此文尚按预印本引用。 |
| [Ziółkowski 等，2026 年 11 月](https://doi.org/10.3390/en19235786) | 研究云量状态的持续时间与小时级光伏出力。 | 用 1、2、3、至少 4 天四档条件频率补充一阶先验，再单独移除。没有拟合完整半马尔可夫模型。 |
| [Bire 等，2026](https://doi.org/10.1016/j.egyai.2026.100825) | 以原预报为参照限制时序卷积网络的订正幅度，并检查跨站差异。 | 将物理订正量直接限制在包络的 10% 或 25%。这两个阈值是本组的对照设定，不能用来评价原论文网络本身。 |
| [Markovics 等，2026](https://doi.org/10.1016/j.egyai.2026.100833) | 统一比较 12 类天气驱动的预测模型，研究精度、特征工程和计算成本。 | 在相同站日与数据权限下加入 ExtraTrees 及 LightGBM。每种树模型都测试直接预测功率、先预测相对辐照度两种方案。 |

各文献的数据、预测长度、损失函数不完全一致。下面给出的所有分数均来自本组对课程数据的运行。我们实现了适用于三站模拟数据的联合拟合、状态判别、条件回归和成对验证，没有使用外部模型权重或把论文中的改善幅度代入本题。

## 为什么同时看温度和辐照度

旧版用预报的平均强度、粗糙度和温度异常找相似日。当天预报偏弱，有时是光照整体偏暗，有时是云层起伏较大。两种情况的平均值可能一样，电站的功率曲线却不同。

在这套模拟数据中，扣除温度日周期后，辐照度和温度预报具有很强的共同变化。为减少白昼长度和太阳高度对波动量的影响，我们在训练前缀中联合估计日照形状和温度周期。预测某一天时，只拟合该日预报内部的关系。

1. **日照轮廓。** 用每个场站自己的正午时刻、共同的年周期白昼长度和余弦幂曲线得到非负模板 $S_t$。先估计日出日落，再把每天的两个线性系数消去，用带回溯的高斯–牛顿迭代修正形状参数。训练期实测照度给出随白昼长度变化的幅值上界。乘 $S_t$ 得到参考包络 $E_t$。
2. **预报信号。** 对扣掉 24 小时谐波的温度预报 $T'_t$ 作日内回归 $F_t≈S_t(a+bT'_t)$，其中 $F_t$ 是辐照度预报。定义 $q_t=T'_t+a/b$，实现中给分母设数值下限。即使夜间 $F_t=0$，全天温度预报仍可描述短时起伏。功率的夜间输出仍为零。
3. **稳定波动尺度。** 对 $q$ 取 $H=\log[(q-L)/(U-q)]$。上下界在训练期按相邻差的高斯准似然拟合，每日方差单独估计，包含变换的雅可比项。实测值 $G_t/E_t$ 单独拟合同类变换，极小的分母与越界值作数值保护。全天预报信号的相邻差均方根为 $V=\sqrt{\sum_{t=1}^{95}(H_{t+1}-H_t)^2/95}$。
4. **状态推断。** 从训练实测的对数波动量做一维三类聚类。对实测只用 $S_t>0.045$ 且相邻两点有效的时刻。每一类在训练中拟合预报信号日均值、$\log V$ 和温度基线异常的三元高斯分布。训练时每个场站独立计转移次数，不跨站连接。预测先验由本站一步转移、合并一步转移、合并持续天数条件转移分别按 25%、25%、50% 组合。每行先加一平滑，用当日预报似然做贝叶斯更新。
5. **逐时求解。** 用一阶自回归近似信号的日内相关性，估计全天水平 $M$。对每一类分别回归实测变换量，均值为 $a_j+bM+c_j(H_t-M)$。日水平斜率取三类斜率的平均，再逐类重估截距、日内系数和残差标准差。对三条正态分布按后验权重求混合中位数，逆变换、乘包络，最后用按站拟合的温度和辐照度关系换算为 MW。中位数对应绝对损失，功率转换仍可能带来额外误差。

![训练期预报水平与短时波动的关系](../figures/08_signal.png)

上图取自 12 月公开自测前的 999 个训练站日。横纵轴来自预报，点的颜色和形状由训练期实测分类决定。三类样本的预报均值存在重叠，波动量对区分橙色一类尤其有帮助。颜色是代理标签，无法用来宣称恢复了真实的 HMM 状态。

## 按时间验证

| 阶段 | 训练前缀天数 | 预测日或取样方式 | 站日数 | 原始岭回归 | 旧版相似日 | 新版 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 短历史检查 | 45、93 | 每个后续 48 天块，前 7 天只作历史 | 246 | 3.5225% | 2.9788% | 2.4133% |
| 开发 | 141、189 | 5 月 29 日至 7 月 8 日、7 月 16 日至 8 月 25 日 | 246 | 3.4799% | 2.7731% | 2.3932% |
| 跨季节复核 | 237、285 | 9 月 2 日至 10 月 12 日、10 月 20 日至 11 月 29 日 | 246 | 2.8203% | 2.1372% | 1.8606% |
| 课程公开自测 | 333 | 12 月 7、15、23、31 日 | 12 | 1.8383% | 1.7391% | 1.2708% |

每块只在开始前拟合一次。预测时只看同站 672 行历史和次日 96 行预报。评分包括夜间，先算逐站 nMAE 再取三站算术平均。训练数据中后两段和 12 月样本已用于旧版报告，本轮用作公开的回顾性复核，无法替代教师的后续盲测。

## 哪些改动值得保留

![保留同一天三站配对的消融区间](../figures/09_ablation.png)

- **波动特征是主要增益。** 复核时去掉它，误差从 1.8606% 升到 2.2957%。去掉日内偏差项会升到 1.9686%。后一种简化在 12 月反而得到 1.2361%，但开发期和复核期都变差，因而没有按 12 个样本改选。
- **历史增益有不确定性。** 将先验换成本站长期比例，误差为 1.9296%。移除持续天数后为 1.8626%。二者与完整模型的配对差值区间均含零。不能把全部提升归功于状态转移。
- **固定限幅可能妨碍大幅纠偏。** 10% 和 25% 限幅的复核误差分别为 2.0669% 和 1.8803%。后者与完整模型的差值区间包含零。
- **树模型也是有效对照。** 基础版 ExtraTrees 和 LightGBM 复核分别为 2.3763% 和 2.3774%，增强版降至 2.0088% 和 2.0121%。增强版同时改变输入、目标和权重，无法把全部收益单独分配给其中一项。
- **稳健性。** 82 个复核日期中有 59 天新版平均误差较小。按日期合并三站，在每段内按 7 天循环区块重采样 5,000 次，新版相对旧版的平均降幅为 0.2766 个百分点，95% 描述性区间为 [0.1677, 0.3757]。改成 14 天得到 [0.1640, 0.3782]。每隔八天取一次，八种起始位置的均值都优于旧版，各组并非独立实验。

## 失败案例与外推限制

C 站 12 月 7 日，新版把中午预测从 8.38 MW 降到 5.76 MW，实际为 4.29 MW。全天误差从 3.3351% 降到 1.1006%。12 月 15 日却仍然高估，中午实际 10.68 MW，预测 13.54 MW。当天的高稳状态权重达 99.37%，只表示模型对分类有信心，没有消除类内强度的偏差。

![C 站的改善与退步](../figures/05_examples.png)

这套模拟数据的两种预报共享很强的日内结构。实际站点若温度预报含独立噪声，或存在限电、遮挡和设备变化，联合关系可能明显减弱。正式盲测的 36 个站日尚无公开真值。

[运行步骤](README.md) · [模型源码](solution.py) · [汇总分数](../results/q3/summary.csv) · [配对区间](../results/q3/paired.csv) · [不重叠抽样](../results/q3/nonoverlap.csv) · [逐日诊断](../results/q3/proxy_cases.csv)

## 参考文献

编号与实验报告一致。题名链接到出版方或预印本记录。

[7] W. Dou, K. Wang, S. Shan, C. Li, K. Zhang, H. Wei, and V. Sreeram. [A correction framework for day-ahead NWP solar irradiance forecast based on sparsely activated multivariate-shapelets information aggregation](https://doi.org/10.1016/j.renene.2025.122638). *Renewable Energy 244 (2025), 122638*.

[8] W. Zhang, S. Li, J. Gao, Z. Liu, and H. Zhang. [Day-Ahead Photovoltaic Power Forecasting Based on Dual NWP Correction with Transitional Weather Classification](https://doi.org/10.26599/PEF.2026.9650021). *Power and Energy Future 1 (2026), 9650021*.

[9] A. Abdellatif, H. Mubarak, H. Ramiah, and J. Kanesan. [A physics-informed TA-GMM-HMM framework for probabilistic weather regime clustering and photovoltaic power prediction](https://doi.org/10.1007/s00477-026-03216-z). *Stochastic Environmental Research and Risk Assessment 40 (2026), 101*.

[10] T. Jing, S. Chen, J. Peng, and M. Li. [Improving day-ahead probabilistic solar irradiance forecasting via shape-prior flow matching for numerical weather prediction downscaling](https://doi.org/10.1016/j.egyai.2026.100887). *Energy and AI 26 (2026), 100887*.

[11] K. Siwek. [A Discrete-Continuous Mixture Formulation for Diffusion-Based Probabilistic Forecasting of Photovoltaic Power](https://arxiv.org/abs/2612.01749). *arXiv:2612.01749 (2026), 预印本*.

[12] J. Ziółkowski, R. Parczewski, Valeriy Kuznetsov, Z. Ciekanowski, M. Chodyka, Vitalii Kuznetsov, S. Kovalyov, V. Druzhinin, O. Lytvynchuk, and K. Klochko. [Forecasting Photovoltaic Power Generation Using a Semi-Markov Cloud-Cover Model and Open Meteorological Data](https://doi.org/10.3390/en19235786). *Energies 19 (23) (2026), 5786*.

[13] C. Bire, H. Y. Lu, and F. Ramezani. [Bounded residual Temporal Convolutional Network for multi-site day-ahead numerical weather prediction global horizontal irradiance correction](https://doi.org/10.1016/j.egyai.2026.100825). *Energy and AI 25 (2026), 100825*.

[14] D. Markovics, G. B. Békési, and M. J. Mayer. [A unified benchmark of deep learning and classical machine learning models for weather-based solar power forecasting: Balancing complexity and skill](https://doi.org/10.1016/j.egyai.2026.100833). *Energy and AI 25 (2026), 100833*.
