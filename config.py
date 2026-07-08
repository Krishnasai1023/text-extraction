import paddle

cfg = paddle.inference.Config()

print(hasattr(cfg, "set_optimization_level"))
print(hasattr(cfg, "tensorrt_optimization_level"))