"""train-live 的评测器。

内置 image_f1（图像级 Precision / Recall / F1 + 置信度阈值扫描）。
自定义评测器只需实现同样签名的三个函数（load_ground_truth / load_predictions /
evaluate_dataset），再把模块路径填进 config.json 的 evaluator 即可替换。
"""
