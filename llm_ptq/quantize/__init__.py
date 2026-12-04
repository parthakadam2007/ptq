"""Quantization backends: RTN, bitsandbytes, GPTQ, AWQ."""

__all__ = [
    "BaseQuantizer",
    "RTNQuantizer",
    "BitsAndBytesQuantizer",
    "GPTQQuantizer",
    "AWQQuantizer",
]

_lazy_map = {
    "BaseQuantizer": ("llm_ptq.quantize.base", "BaseQuantizer"),
    "QuantConfig": ("llm_ptq.quantize.base", "QuantConfig"),
    "RTNQuantizer": ("llm_ptq.quantize.rtn", "RTNQuantizer"),
    "BitsAndBytesQuantizer": ("llm_ptq.quantize.bnb", "BitsAndBytesQuantizer"),
    "GPTQQuantizer": ("llm_ptq.quantize.gptq", "GPTQQuantizer"),
    "AWQQuantizer": ("llm_ptq.quantize.awq", "AWQQuantizer"),
}


def __getattr__(name):
    if name in _lazy_map:
        import importlib
        mod_name, attr = _lazy_map[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'llm_ptq.quantize' has no attribute {name!r}")
