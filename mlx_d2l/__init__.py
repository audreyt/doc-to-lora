def __getattr__(name):
    if name == "D2LModel":
        from mlx_d2l.model import D2LModel
        return D2LModel
    raise AttributeError(f"module 'mlx_d2l' has no attribute {name!r}")

__all__ = ["D2LModel"]
