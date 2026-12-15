"""Run real browser modules in Node over offset views, preserving every array bit."""

import base64
import json
import subprocess
from pathlib import Path

import numpy as np

TYPES = {
    "float64": "Float64Array",
    "float32": "Float32Array",
    "uint8": "Uint8Array",
    "uint16": "Uint16Array",
    "int8": "Int8Array",
    "int64": "BigInt64Array",
    "uint32": "Uint32Array",
    "int32": "Int32Array",
}
# Preserve NaNs and all float bits. Use nonzero offsets, like real WASM views.
NODE = """
import {readFileSync} from 'node:fs';
const source = readFileSync(process.argv[1]);
const js = await import('data:text/javascript;base64,' + source.toString('base64'));
const [name, ...args] = JSON.parse(readFileSync(0, 'utf8'));
const views = args.map(arg => {
    if (!Array.isArray(arg)) return arg;
    const data = Buffer.from(arg[1], 'base64');
    const bytes = new Uint8Array(data.length + 8);
    bytes.set(data, 8);
    return new globalThis[arg[0]](bytes.buffer, 8);
});
js[name](...views);
console.log(JSON.stringify(views.filter(ArrayBuffer.isView).map(view =>
    Buffer.from(view.buffer, view.byteOffset, view.byteLength).toString('base64'))));
"""


class Exports:
    def __getattr__(self, name):
        return name


def node_call(module, name, *args):
    path = Path(__file__).resolve().parents[1] / "web" / (module + ".js")
    arrays = []
    payload = [name]
    for arg in args:
        if isinstance(arg, np.ndarray):
            if not arg.flags.c_contiguous:
                raise AssertionError("non-contiguous JS argument")
            arrays.append(arg)
            payload.append([TYPES[arg.dtype.name], base64.b64encode(arg.tobytes()).decode()])
        else:
            payload.append(arg)
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", NODE, str(path)],
        input=json.dumps(payload, allow_nan=False),
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if proc.returncode:
        raise AssertionError(proc.stderr)
    for a, data in zip(arrays, json.loads(proc.stdout), strict=True):
        result = np.frombuffer(base64.b64decode(data), a.dtype).reshape(a.shape)
        if a.flags.writeable:
            a[...] = result
        else:
            np.testing.assert_array_equal(a, result)
