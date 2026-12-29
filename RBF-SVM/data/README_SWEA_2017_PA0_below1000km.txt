MAVEN SWEA——2017年低高度实验数据库说明
============================================================

一、文件与用途

数据文件：SWEA_2017_PA0_below1000km.h5
文件格式：HDF5。
文件大小：523,914,661 字节，约 524 MB。
用途：应用光电子识别模型，并按高度、太阳天顶角、地方时、位置、
      季节和磁场强度等参数分析预测结果的分布。

共包含 356 个有效观测日、2,130,169 条能谱，每条能谱64个能道。
首末观测日期：2017-01-01 至 2017-12-31；并非全年每一天均有保留记录。

原始能谱来源：E:\data2\MAVEN\swea\arcpad\ 中的 MAVEN SWEA L2 ARCPAD CDF。
环境量来源：本地 MAVEN KP 日文件中的 SPICE 和 MAG 参数。
本文件从 SWEA_PA0_below1000km.h5 提取，原全时段数据库保留。

二、筛选与俯仰角选择

保留条件：UTC年份为2017，且有效高度满足 0 <= altitude_km < 1000。
不含恰好1000 km的记录。高度缺测无法判断筛选条件，不进入此库。
每天保留满足条件的全部已有时刻，不再抽取部分时段。
没有额外按磁场完整性或SWEA质量标志删除记录，使用时可自行筛选。

目标方向为最接近0°的俯仰角，不是180°方向。
每个时刻，计算各实际角度通道跨能量的有效俯仰角中位数，选择最小者。
一条能谱的64个能道来自同一个真实角度通道，不做角度通量平均。
通道编号可以随时刻变化，实际角度不一定恰好是0°。
应使用保存的实际俯仰角，而不要假定所有能谱都在精确0°处测量。

三、文件结构

/dates              有数据的日期列表，YYYYMMDD格式。
/days/YYYYMMDD/     该日能谱、环境量和预测结果。
/day_audit/         对应2017年源日期的筛选计数、缺测计数和来源记录。
/readme             内嵌的简要说明。

以下N为某一天保留的记录数。
除 energy_eV 外，各时间序列字段的第i行都对应同一条 flux[i] 能谱。

四、每日数据字段

time_unix                float64，(N,)
                         UTC Unix秒，起点为1970-01-01 00:00:00 UTC。

energy_eV                float32，(64,)
                         能量，单位eV，保持原始降序。不是逐时刻数据。

flux                     float32，(N,64)
                         线性差分能量通量，未取对数。
                         单位 eV/(eV cm^2 sr s)。
                         非法值转NaN；原来的零值保留。

pitch_angle_deg          float32，(N,64)
                         所选通道各能道的实际俯仰角，单位度。

representative_pa_deg    float32，(N,)
                         所选通道跨能量的有效俯仰角中位数，单位度。

pa_channel_index         int8，(N,)
                         原始角度通道号，从0开始；-1表示无有效角度通道。

quality                  uint8，(N,)
                         原SWEA质量标志：2=良好，0=异常，1=未知。

binning                  uint8，(N,)
                         原SWEA分箱标志。课程现有分类流程要求 binning==1。

longitude_deg            float32，(N,)
                         GEO东经，范围0–360°。

latitude_deg             float32，(N,)
                         GEO大地纬度（areodetic），范围-90–90°。

local_solar_time_h        float32，(N,)
                         航天器位置的地方太阳时，单位小时，范围0–24。

solar_longitude_deg      float32，(N,)
                         火星季节太阳经度Ls，单位度，范围0–360。
                         Ls=0表示北半球春分；不是航天器GEO经度。

altitude_km              float32，(N,)
                         相对IAU火星参考椭球的高度，单位km。
                         椭球赤道半径3396.2 km、极半径3376.2 km。
                         不是相对局部地形表面的高度。

sza_deg                  float32，(N,)
                         太阳天顶角，单位度，范围0–180。

mag_bx_mso_nT            float32，(N,)，MSO坐标系磁场X分量，单位nT。
mag_by_mso_nT            float32，(N,)，MSO坐标系磁场Y分量，单位nT。
mag_bz_mso_nT            float32，(N,)，MSO坐标系磁场Z分量，单位nT。

background_b_nT          float32，(N,)
                         背景磁场强度，采用MAG实测环境总磁场模长：
                         sqrt(Bx^2 + By^2 + Bz^2)，单位nT。
                         由时间配准后的分量计算，不是地壳磁场模型，
                         也未另加低通滤波或滑动平均。

mag_rms_nT               float32，(N,)
                         原KP提供的磁场RMS偏差，单位nT。

prediction               int8，(N,)
                         既有模型预测：-1=未分类，0=非光电子，1=光电子。
                         这是模型输出，不是人工标注真值。

model_score              float32，(N,)
                         所选HGB模型对光电子类别的概率输出。
                         未做概率校准，不应解释为经过校准的可信度。

source_row_index         int32，(N,)
                         在原全量库 SWEA_all_days_PA0.h5 同一天组中的行号，
                         从0开始；不是在中间的低高度子集中的行号。

每日属性保留数据来源、模型标识、记录数、通量SHA256等追溯信息。

五、环境参数时间配准与缺测

根据实际UTC时间将KP参数配准到SWEA时刻。
仅在相邻有效观测之间插值，不外推，不跨越超过32秒的采样空档。
经度、Ls、地方时采用周期插值，避免0/360°或0/24小时跨界造成伪跳变。
磁场先插值各分量，再计算模长。

NaN表示缺测，不应填为零后用于物理统计。
本2017年子集中：
  经度、纬度、Ls、高度、SZA：无缺测。
  地方太阳时：120条缺测。
  背景磁场模长：2,783条缺测。
能谱自身仍可能存在NaN或零值，需按模型的有效能道规则处理。

六、与标注训练数据的区别

本文件的 flux 是线性通量。
P1_training.h5 的 X 则已是原流程保存的 abs(log10(flux)) 数值。
不能直接把这里的原始flux送入按训练X拟合的分类器。
必须沿用课程代码的能道匹配、通量变换、有效能道筛选、缺测填补等步骤。
对于非正通量，应按现有预处理规则处理，不能直接取log10。

本文件中的 prediction 可用于展示已有模型结果，不能当作真值评估新模型，
也不应作为输入特征或重新标注训练集。
按高度、SZA等绘制预测光电子比例时，应明确质量筛选和有效分类样本分母。
仅有能谱分类结果不足以单独确定磁场拓扑；还需结合角分布、磁场和位置等信息。

七、Python 最简读取示例

以下代码假定当前工作目录为本 README 所在的 data 文件夹：

import h5py
import numpy as np

with h5py.File('SWEA_2017_PA0_below1000km.h5', 'r') as f:
    print(list(f['days']))          # 查看可用日期
    day = f['days']['20170101']
    energy = day['energy_eV'][:]
    flux = day['flux'][:]
    altitude = day['altitude_km'][:]
    sza = day['sza_deg'][:]
    b = day['background_b_nT'][:]
    label = day['prediction'][:]
    valid = ((day['quality'][:] == 2)
             & (day['binning'][:] == 1)
             & (label >= 0))
    if valid.any():
        print('有效分类样本数:', valid.sum())
        print('预测光电子比例:', np.mean(label[valid] == 1))

推荐逐日读取，避免一次加载整个文件。
作能谱图时将能量轴及通量列同时排序，只在对数坐标上绘制正通量，
并高亮19–27 eV及60–70 eV能段。

八、代码与核验

上级目录中的 08_read_low_altitude_database.py 为课堂读取示例。
提取脚本：../database_tools/extract_2017_database.py。
核验报告：../database_tools/2017_database_report.json。
已检查所有保留记录的UTC年份、高度范围、字段维度，并逐日逐字段
与父数据库核对，同时验证所有能谱的SHA256校验和。

配套标注训练数据：P1_training.h5。
请同时阅读 README_P1_training.txt。
