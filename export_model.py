"""
Model Export & Optimization
=============================
Export to ONNX with optional quantization for edge deployment.
"""
import os, sys, logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from config import WEIGHTS_DIR, EXPORT_DIR, ONNX_OPSET

logger = logging.getLogger(__name__)


def export_onnx(weights_path: str = None, output_dir: str = None) -> dict:
    """Export YOLOv8 model to ONNX format."""
    from ultralytics import YOLO

    weights = weights_path or os.path.join(WEIGHTS_DIR, "plate_detector_best.pt")
    out = output_dir or EXPORT_DIR

    if not os.path.exists(weights):
        raise FileNotFoundError(f"Weights not found: {weights}")

    model = YOLO(weights)
    onnx_path = model.export(format="onnx", opset=ONNX_OPSET, simplify=True)

    size_mb = round(os.path.getsize(onnx_path) / (1024*1024), 2)
    logger.info(f"Exported ONNX: {onnx_path} ({size_mb} MB)")

    return {"onnx_path": str(onnx_path), "size_mb": size_mb}


def quantize_onnx(onnx_path: str) -> dict:
    """Apply INT8 quantization to ONNX model."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType

        quant_path = onnx_path.replace(".onnx", "_quantized.onnx")
        quantize_dynamic(onnx_path, quant_path, weight_type=QuantType.QUInt8)

        orig_size = os.path.getsize(onnx_path) / (1024*1024)
        quant_size = os.path.getsize(quant_path) / (1024*1024)

        logger.info(f"Quantized: {orig_size:.2f}MB → {quant_size:.2f}MB")
        return {
            "quantized_path": quant_path,
            "original_mb": round(orig_size, 2),
            "quantized_mb": round(quant_size, 2),
            "reduction": f"{(1 - quant_size/orig_size)*100:.1f}%"
        }
    except ImportError:
        logger.error("onnxruntime quantization not available")
        return {"error": "onnxruntime quantization not available"}


def benchmark_onnx(onnx_path: str, iterations: int = 50) -> dict:
    """Benchmark ONNX inference speed."""
    import onnxruntime as ort
    import numpy as np
    import time

    session = ort.InferenceSession(onnx_path)
    inp = session.get_inputs()[0]
    shape = inp.shape
    dummy = np.random.randn(*[s if isinstance(s, int) else 1
                              for s in shape]).astype(np.float32)

    # Warmup
    for _ in range(5):
        session.run(None, {inp.name: dummy})

    times = []
    for _ in range(iterations):
        t0 = time.time()
        session.run(None, {inp.name: dummy})
        times.append((time.time() - t0) * 1000)

    return {
        "avg_ms": round(sum(times)/len(times), 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "iterations": iterations
    }


if __name__ == "__main__":
    import argparse, json
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=os.path.join(WEIGHTS_DIR, "plate_detector_best.pt"))
    p.add_argument("--quantize", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    a = p.parse_args()

    result = export_onnx(a.weights)
    print(json.dumps(result, indent=2))

    if a.quantize:
        qr = quantize_onnx(result["onnx_path"])
        print(json.dumps(qr, indent=2))

    if a.benchmark:
        path = result["onnx_path"]
        br = benchmark_onnx(path)
        print(json.dumps(br, indent=2))
