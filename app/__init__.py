"""QC 质检线 LoRA 混批推理服务。

共享线性分类底座 W（float64），每条质检线持有自己的 LoRA 适配器 A、B。
"""

__version__ = "1.0.0"
