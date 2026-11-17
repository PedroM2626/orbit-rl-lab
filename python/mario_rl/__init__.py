"""Native batched simulation; install the `gym` extra for the Gymnasium adapter."""

from .env import BatchEnv, NativeError

__all__ = ["BatchEnv", "NativeError"]


def __getattr__(name):
    if name == "MarioEnv":
        from .gym import MarioEnv

        return MarioEnv
    raise AttributeError(name)
