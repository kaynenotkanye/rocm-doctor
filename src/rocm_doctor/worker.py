"""Isolated HIP loader. Executed as source in a fresh interpreter."""
import ctypes as c
import json
import re
import resource
import sys


def probe(libraries, enumerate_devices):
    errors = []
    for path in libraries:
        try:
            hip = c.CDLL(path)
            break
        except OSError as exc:
            errors.append(str(exc))
    else:
        return {"errors": errors}

    result = {"library": path}
    # Linux exposes the actual file chosen by the dynamic loader here.
    with open("/proc/self/maps", encoding="utf-8", errors="replace") as mappings:
        for line in mappings:
            fields = line.rstrip().split(None, 5)
            if len(fields) == 6 and "/libamdhip64.so" in fields[5]:
                result["library"] = fields[5]
                break
    if enumerate_devices:
        count = c.c_int()
        status = hip.hipGetDeviceCount(c.byref(count))
        result["status"] = status
        if status == 0:
            if not 0 <= count.value <= 1024:
                raise ValueError("invalid HIP device count")
            devices = []
            names = {}
            for ordinal in range(count.value):
                pci = c.create_string_buffer(64)
                if hip.hipDeviceGetPCIBusId(pci, len(pci), ordinal):
                    raise ValueError("could not identify HIP device")
                address = pci.value.decode("ascii").lower()
                match = re.fullmatch(r"([0-9a-f]{4,8})(:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", address)
                if not match:
                    raise ValueError("invalid HIP PCI address")
                devices.append(f"{int(match[1], 16):04x}{match[2]}")
                name = c.create_string_buffer(256)
                if hip.hipDeviceGetName(name, len(name), ordinal) == 0:
                    names[devices[-1]] = name.value.decode("utf-8", errors="replace")
            result["devices"] = devices
            result["names"] = names
    return result


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    print(json.dumps(probe(json.loads(sys.argv[1]), sys.argv[2] == "enumerate")))
