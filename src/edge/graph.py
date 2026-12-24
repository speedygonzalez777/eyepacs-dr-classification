"""Static ONNX graph accounting for edge deployments."""

from collections import Counter
import math

import onnx
from onnx import helper, shape_inference


def profile_graph(model):
    """Count convolution and matrix MACs and approximate live tensor bytes."""
    graph = shape_inference.infer_shapes(model, strict_mode=True, data_prop=True).graph
    initializers = {item.name: item for item in graph.initializer}
    shapes = {name: tuple(item.dims) for name, item in initializers.items()}
    tensors = {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        tensor = value.type.tensor_type
        if not tensor.HasField("shape") or any(not d.HasField("dim_value") for d in tensor.shape.dim):
            continue
        shape = tuple(d.dim_value for d in tensor.shape.dim)
        shapes[value.name] = shape
        tensors[value.name] = (shape, math.prod(shape) * helper.tensor_dtype_to_np_dtype(tensor.elem_type).itemsize)

    # Count references so intermediate storage is released after the last consumer.
    # This assumes sequential execution in graph order, without aliasing or fusion.
    uses = Counter(name for node in graph.node for name in node.input)
    uses.update(value.name for value in graph.output)
    live = {value.name: tensors[value.name][1] for value in graph.input if value.name not in initializers}
    live_bytes = peak = sum(live.values())
    largest = []
    macs = Counter()
    operators = Counter()
    unknown_shapes = []
    uncounted = []
    for node in graph.node:
        op = node.op_type
        operators[f"{node.domain or 'ai.onnx'}::{op}"] += 1
        for name in node.output:
            if name in tensors and op != "Constant":
                shape, size = tensors[name]
                largest.append((size, name, op, shape))
                live[name] = size
                live_bytes += size
            elif name and op != "Constant":
                unknown_shapes.append(name)
        peak = max(peak, live_bytes)
        if op in {"Conv", "Gemm", "MatMul"}:
            out = shapes.get(node.output[0])
            weights = shapes.get(node.input[1])
            if out is None or weights is None:
                uncounted.append(node.name or node.output[0])
            else:
                if op == "Conv":
                    reduction = math.prod(weights[1:])
                elif op == "Gemm":
                    transposed = any(a.name == "transB" and a.i for a in node.attribute)
                    reduction = weights[1 if transposed else 0]
                else:
                    reduction = weights[-2]
                macs[op] += math.prod(out) * reduction
        for name in node.input:
            uses[name] -= 1
            if uses[name] == 0:
                live_bytes -= live.pop(name, 0)
        for name in node.output:
            if uses[name] == 0:
                live_bytes -= live.pop(name, 0)

    return {
        "opsets": {entry.domain or "ai.onnx": entry.version for entry in model.opset_import},
        "ir_version": model.ir_version,
        "operators": dict(sorted(operators.items())),
        "initializer_bytes": sum(math.prod(item.dims) * helper.tensor_dtype_to_np_dtype(item.data_type).itemsize
                                 for item in initializers.values()),
        "conv_matrix_macs": sum(macs.values()),
        "macs_by_op": dict(macs),
        "uncounted_mac_nodes": uncounted,
        "unresolved_activation_shapes": unknown_shapes,
        "peak_live_tensor_bytes": peak,
        "largest_activations": [{"bytes": n, "name": name, "operator": op, "shape": shape}
                                for n, name, op, shape in sorted(largest, reverse=True)[:6]],
    }
