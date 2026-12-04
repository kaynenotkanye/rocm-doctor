"""Worker source executed by the Python interpreter used for the workload."""
import importlib.util
import json
import math
import sys


def inspect(result):
    if importlib.util.find_spec("torch") is None:
        result["outcome"] = "absent"
        return

    import torch

    hip = getattr(torch.version, "hip", None)
    cuda = getattr(torch.version, "cuda", None)
    result["torch"] = {"version": str(torch.__version__), "hip": hip, "cuda": cuda,
                       "backend": "hip" if hip else "cuda" if cuda else "cpu"}
    if not hip:
        result["outcome"] = "non-hip"
        return

    result["outcome"] = "runtime"
    try:
        # Explicit initialization surfaces runtime errors that device_count can hide.
        torch.cuda.init()
    except RuntimeError as exc:
        # HIP builds can retain the CUDA wording in their initialization error.
        no_devices = ("no hip gpus are available", "no cuda gpus are available")
        if not any(message in str(exc).lower() for message in no_devices):
            raise
        result.update(outcome="no-devices", devices=[], error=str(exc))
        return

    count = torch.cuda.device_count()
    result["devices"] = []
    if count == 0:
        result["outcome"] = "no-devices"
        return
    for index in range(count):
        properties = torch.cuda.get_device_properties(index)
        result["devices"].append({
            "index": index,
            "name": properties.name,
            "gfx": getattr(properties, "gcnArchName", None),
            "total_memory_bytes": properties.total_memory,
        })
    result["outcome"] = "ready"


def compute(result, index):
    import torch

    expected_output = 14.0
    expected_gradients = [4.0, 6.0, -4.0]
    result.update(device_index=index, expected_output=expected_output, expected_gradients=expected_gradients,
                  rtol=1e-5, atol=1e-6)
    if not torch.version.hip:
        result["outcome"] = "non-hip"
        return

    device = torch.device("cuda", index)
    result["outcome"] = "compute"
    x = torch.tensor([1.0, 2.0, -3.0], device=device, dtype=torch.float32, requires_grad=True)
    output = (x.square() + 2 * x).sum()
    output.backward()
    gradient = x.grad
    result["tensor_devices"] = {
        "input": str(x.device),
        "output": str(output.device),
        "gradient": str(gradient.device) if gradient is not None else None,
    }
    if gradient is None:
        result["outcome"] = "missing-gradient"
        return
    if any(tensor.device != device for tensor in (x, output, gradient)):
        result["outcome"] = "placement"
        return

    result["outcome"] = "synchronize"
    torch.cuda.synchronize(device)
    result["outcome"] = "compute"
    actual_output = output.item()
    actual_gradients = gradient.tolist()
    result["output"] = actual_output if math.isfinite(actual_output) else str(actual_output)
    result["gradients"] = [value if math.isfinite(value) else str(value) for value in actual_gradients]
    matches_output = math.isclose(actual_output, expected_output, rel_tol=result["rtol"], abs_tol=result["atol"])
    matches_gradients = len(actual_gradients) == len(expected_gradients) and all(
        math.isclose(actual, expected, rel_tol=result["rtol"], abs_tol=result["atol"])
        for actual, expected in zip(actual_gradients, expected_gradients)
    )
    result.update(output_matches=matches_output, gradients_match=matches_gradients,
                  outcome="ready" if matches_output and matches_gradients else "incorrect")


if __name__ == "__main__":
    result = {"outcome": "import", "python": {"executable": sys.executable, "prefix": sys.prefix,
                                             "version": sys.version.split()[0]}}
    try:
        if sys.argv[1] == "inspect":
            inspect(result)
        else:
            compute(result, int(sys.argv[2]))
    except Exception as exc:
        result["error"] = "{}: {}".format(type(exc).__name__, str(exc)[:2048])
    print("\nROCM_DOCTOR_PYTORCH " + json.dumps(result, allow_nan=False), flush=True)
