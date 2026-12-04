"""Calibration data loading and selection utilities."""

__all__ = ["load_calibration_data", "CalibrationDataset", "CalibrationSelector", "CalibConfig"]


def __getattr__(name):
    if name in ("load_calibration_data", "CalibrationDataset", "CalibConfig"):
        from .dataset import load_calibration_data, CalibrationDataset, CalibConfig
        globals().update({
            "load_calibration_data": load_calibration_data,
            "CalibrationDataset": CalibrationDataset,
            "CalibConfig": CalibConfig,
        })
        return globals()[name]
    if name == "CalibrationSelector":
        from .selector import CalibrationSelector
        globals()["CalibrationSelector"] = CalibrationSelector
        return CalibrationSelector
    raise AttributeError(f"module 'llm_ptq.calib' has no attribute {name!r}")
