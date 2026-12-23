import logging
import os
import sys

import cv2
import numpy as np
from cv2 import createCLAHE
from PIL import Image
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.utils.output import RapidOCROutput

from utils.singletonmeta import SingletonMeta


def _isolated_options(platform: str, display: str | None, cpus: int | None) -> dict[str, int]:
    """Bound each ONNX pool on the isolated Linux display, keeping the calibrated image size."""
    if platform != "linux" or display not in {f":{n}" for n in range(2, 10)} or (cpus or 0) <= 8:
        return {}
    # The Windows config path falls back to the library defaults on Linux. In replay
    # eight threads gave the lowest batch latency among 2, 4, 6, 8 and automatic.
    return {"EngineConfig.onnxruntime.intra_op_num_threads": 8, "EngineConfig.onnxruntime.inter_op_num_threads": 8}


class _EmptyDetectionFilter(logging.Filter):
    """Drop repetitive RapidOCR empty-detection warnings while keeping real errors."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "The text detection result is empty" not in record.getMessage()


def _install_empty_detection_filter(logger_name: str = "RapidOCR") -> None:
    rapid_logger = logging.getLogger(logger_name)
    if not any(isinstance(f, _EmptyDetectionFilter) for f in rapid_logger.filters):
        rapid_logger.addFilter(_EmptyDetectionFilter())
    for handler in rapid_logger.handlers:
        if not any(isinstance(f, _EmptyDetectionFilter) for f in handler.filters):
            handler.addFilter(_EmptyDetectionFilter())


class OCR(metaclass=SingletonMeta):
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.engine = RapidOCR(
            params={
                **_isolated_options(sys.platform, os.environ.get("AALC_ISOLATED_DISPLAY"), os.cpu_count()),
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet.CH,
                "Det.model_type": ModelType.MOBILE,
                "Det.ocr_version": OCRVersion.PPOCRV4,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": LangRec.CH,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.ocr_version": OCRVersion.PPOCRV4,
            },
            config_path=r"assets\config\default_rapidocr.yaml",
        )
        _install_empty_detection_filter()

    def run(self, image: Image.Image | np.ndarray | str) -> RapidOCROutput:
        """执行OCR识别，支持Image对象、文件路径和np.ndarray对象"""
        try:
            if isinstance(image, str):
                with Image.open(image) as image_file:
                    image_array = np.array(image_file)
            elif isinstance(image, Image.Image):
                image_array = np.array(image)
            elif isinstance(image, np.ndarray):
                image_array = image
            else:
                image_array = np.array(image)

            if image_array.ndim == 2:
                img_cv_gray = image_array
            elif image_array.ndim == 3:
                channel_count = image_array.shape[2]
                if channel_count == 1:
                    img_cv_gray = image_array[:, :, 0]
                elif channel_count == 3:
                    img_cv = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
                    img_cv_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
                elif channel_count == 4:
                    img_cv = cv2.cvtColor(image_array, cv2.COLOR_RGBA2BGR)
                    img_cv_gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
                else:
                    raise ValueError(f"不支持的图像通道数: {channel_count}")
            else:
                raise ValueError(f"不支持的图像维度: {image_array.ndim}")

            # 自适应均衡化(均值化后更亮)
            clahe = createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            processed_image = clahe.apply(img_cv_gray)
            results = self.engine(processed_image)
            self.log_results(results)
            return results
        except Exception as e:
            self.logger.error(e)
            return RapidOCROutput()

    def log_results(self, ocr_results: RapidOCROutput) -> None:
        """记录OCR识别记录"""
        self.logger.debug(f"OCR识别结果：{ocr_results.txts}")
