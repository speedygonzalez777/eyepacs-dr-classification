"""Input, output and CPU session contracts shared by export and standalone benchmarking."""

import numpy as np


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def prepare_inputs(rgb, support, metadata):
    """Normalize previously cropped, enhanced and resized uint8 RGB."""
    shape = metadata["inputs"][0]["shape"]
    height, width = shape[-2:]
    if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB of shape {(height, width, 3)}")
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    x /= np.float32(255)
    x -= np.asarray(metadata["preprocessing"]["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    x /= np.asarray(metadata["preprocessing"]["std"], dtype=np.float32).reshape(1, 3, 1, 1)
    inputs = {metadata["inputs"][0]["name"]: x}
    if len(metadata["inputs"]) == 2:
        if support is None or support.shape != (height, width) or support.dtype != np.bool_:
            raise ValueError(f"Expected bool support of shape {(height, width)}")
        inputs[metadata["inputs"][1]["name"]] = np.ascontiguousarray(support[None, None])
    return inputs


def prepare_raw(path, metadata):
    """Run the same OpenCV routines as EyePACS training and replay."""
    if __package__:
        from src.data import preprocessing
    else:
        import preprocessing

    preprocessing.cv2.setNumThreads(1)
    method = metadata["preprocessing"]["method"]
    size = metadata["inputs"][0]["shape"][-1]
    if method == "crop_clahe_resize_with_support":
        return preprocessing.preprocess_crop_clahe_resize_with_support(path, size)
    return preprocessing.PREPROCESSING_FUNCTIONS[method](path, size=size), None


def predictions(logits, operating_points):
    """Return grades and the archived binary and adjacent-grade decision endpoints."""
    if logits.shape != (1, 5) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("Expected finite float32 logits of shape (1, 5)")
    probabilities = np.exp(logits[0] - logits[0].max())
    probabilities /= probabilities.sum()
    dr_probability = float(probabilities[1:].sum().clip(0, 1))
    dr01_margin = float(logits[0, 1] - logits[0, 0])
    decisions = {}
    for name, point in operating_points.items():
        score = dr_probability if point["score"] == "any_dr_probability" else dr01_margin
        # The repository's NumPy comparisons use the score array's FP32 dtype.
        score, threshold = np.float32(score), np.float32(point["threshold"])
        decisions[name] = bool(score >= threshold if point["comparison"] == ">=" else score > threshold)
    return {"grade": int(logits.argmax()), "any_dr_probability": dr_probability,
            "dr01_margin": dr01_margin, "decisions": decisions}


def cpu_session(path, threads, *, arena=True, optimization="extended", optimized_path=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = {
        "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[optimization]
    options.enable_cpu_mem_arena = arena
    options.enable_mem_pattern = arena
    if optimized_path is not None:
        options.optimized_model_filepath = str(optimized_path)
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected execution providers: {session.get_providers()}")
    return session
