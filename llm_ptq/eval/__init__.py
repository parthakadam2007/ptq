"""Evaluation utilities: perplexity, zero-shot tasks, memory, speed."""

__all__ = [
    "compute_perplexity",
    "run_zero_shot_tasks",
    "measure_gpu_memory",
    "measure_throughput",
    "EvalReporter",
]

_lazy_map = {
    "compute_perplexity": ("llm_ptq.eval.perplexity", "compute_perplexity"),
    "run_zero_shot_tasks": ("llm_ptq.eval.tasks", "run_zero_shot_tasks"),
    "measure_gpu_memory": ("llm_ptq.eval.memory", "measure_gpu_memory"),
    "measure_throughput": ("llm_ptq.eval.speed", "measure_throughput"),
    "EvalReporter": ("llm_ptq.eval.reporter", "EvalReporter"),
}


def __getattr__(name):
    if name in _lazy_map:
        import importlib
        mod_name, attr = _lazy_map[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'llm_ptq.eval' has no attribute {name!r}")
