"""Keep the weights in half precision, compute in full: each large float32
initializer becomes a float16 initializer followed by a Cast to float32.
  python -I -B to_half_weights.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

m = onnx.load(sys.argv[1])
g = m.graph
keep, casts, saved = [], [], 0
for init in g.initializer:
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.size >= 1024:
        small = arr.astype(np.float16)
        back = small.astype(np.float32)
        # a weight that does not survive half precision stays as it is
        if np.isfinite(small).all() and np.max(np.abs(back - arr)) <= 1e-2 * max(1.0, np.max(np.abs(arr))):
            name16 = init.name + "__f16"
            keep.append(numpy_helper.from_array(small, name16))
            casts.append(helper.make_node("Cast", [name16], [init.name], to=TensorProto.FLOAT,
                                          name="cast_" + init.name.replace("/", "_")))
            saved += arr.nbytes - small.nbytes
            continue
    keep.append(init)
del g.initializer[:]
g.initializer.extend(keep)
nodes = list(g.node)
del g.node[:]
g.node.extend(casts + nodes)
onnx.save(m, sys.argv[2])
print("casts", len(casts), "bytes saved", saved)
