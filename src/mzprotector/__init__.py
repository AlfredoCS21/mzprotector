"""Protector Matriz Cero: estabilidad frente a picos de gradiente y NaN para cualquier optimizador de PyTorch."""
from .protector import Protector, proteger
from .optim import AdamMZ, AdamMZ2

__all__ = ["Protector", "proteger", "AdamMZ", "AdamMZ2"]
__version__ = "1.4.0"
