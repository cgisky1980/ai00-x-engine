"""Lower fixed-shape ONNX graphs to the engine's shared CUDA/Vulkan instruction stream."""
import json
from math import prod
import numpy as np
import onnx
from onnx import helper, numpy_helper


def compile_graph(path, dst):
    g = onnx.load(path).graph
    weights = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*g.value_info, *g.input, *g.output]}
    attrs = lambda node: {a.name: helper.get_attribute_value(a) for a in node.attribute}
    for node in g.node:
        if node.op_type == "Constant":
            weights[node.output[0]] = numpy_helper.to_array(attrs(node)["value"])
    shapes.update({k: list(v.shape) for k, v in weights.items()})
    size = lambda key: prod(shapes[key])
    src, out = g.input[0].name, g.output[0].name
    offsets = {src: 0}
    last = {key: i for i, node in enumerate(g.node) for key in node.input}
    last[out] = len(g.node)
    arena = size(src)
    free, active, ops = [], {}, []
    data = bytearray()

    def ref(key):
        if key in weights and key not in offsets:
            offsets[key] = -1 - len(data) // 4
            data.extend(weights[key].astype("<f4").tobytes())
        return offsets[key]

    for index, node in enumerate(g.node):
        op, d, xs = node.op_type, attrs(node), node.input
        if op == "Constant":
            continue
        for pos, (end, length) in list(active.items()):
            if end < index:
                free.append((length, pos))
                del active[pos]
        a, y = xs[0], node.output[0]
        s, t = shapes[a], shapes[y]
        if op in ("Reshape", "Squeeze"):
            assert size(a) == size(y)
            pos = offsets[y] = ref(a)
            if pos in active:
                end, length = active[pos]
                active[pos] = max(end, last[y]), length
            continue
        for key in node.output:
            n = size(key)
            assert n > 0
            slot = min((pair for pair in free if pair[0] >= n), default=None)
            if slot:
                free.remove(slot)
                length, pos = slot
            else:
                length, pos = n, arena
                arena += n
            offsets[key] = pos
            active[pos] = last[key], length

        def emit(code, args=(), inputs=None, target=y, count=None):
            refs = [ref(k) for k in (inputs or [a])]
            assert len(refs) <= 3 and len(args) <= 12
            ops.append([code, count or size(target), offsets[target], *refs,
                        *([0] * (3-len(refs))), *args, *([0] * (12-len(args)))])

        if op in ("Conv", "ConvTranspose"):
            assert d.get("dilations", [1, 1]) == [1, 1]
            if len(xs) == 2:
                weights[y + ".bias"] = np.zeros(t[1])
            params = [*s[1:], *t[1:], *d["kernel_shape"], *d["strides"], *d["pads"][:2]]
            group = d.get("group", 1)
            assert group == 1 or group == s[1] == t[1]
            emit(3 if op == "ConvTranspose" else 2 if group > 1 else 1,
                 params, list(xs) if len(xs) == 3 else [*xs, y + ".bias"])
        elif op in ("Add", "Sub", "Mul", "Div"):
            def broadcast(k):
                dims = shapes[k]
                if size(k) in (1, size(y)) or all(i in (1,j) for i,j in zip(reversed(dims),reversed(t))) and size(k) == t[-1]:
                    return [size(k), 1]
                tail = len(dims)
                while tail and dims[tail-1] == 1:
                    tail -= 1
                assert dims[:tail] == t[:tail]
                return [size(k), prod(t[tail:])]
            emit(4 + ["Add","Sub","Mul","Div"].index(op), broadcast(a)+broadcast(xs[1]), xs)
        elif op in ("Sigmoid", "HardSigmoid", "HardSwish", "Relu", "Sqrt", "Pow"):
            if op == "Pow":
                assert weights[xs[1]].item() == 2
            emit(8 + ["Sigmoid","HardSigmoid","HardSwish","Relu","Sqrt","Pow"].index(op),
                 [int(d.get("alpha", 0) > 0.19)])
        elif op in ("Concat", "Slice", "Split"):
            axis = (int(weights[xs[3]].item()) if op == "Slice" else d["axis"]) % len(s)
            unit = prod(s[axis+1:])
            offset = 0
            if op == "Slice":
                offset = int(weights[xs[1]].item()) * unit
                assert offset >= 0 and (len(xs) < 5 or weights[xs[4]].item() == 1)
            for k, v in ([(k,y) for k in xs] if op == "Concat" else [(a,k) for k in node.output]):
                p, q = shapes[k][axis]*unit, shapes[v][axis]*unit
                assert offset + min(p,q) <= max(p,q)
                emit(14, [p,q,offset], [k], v, min(size(k),size(v)))
                offset += min(p,q)
        elif op == "Transpose":
            order = d["perm"]
            emit(15, [len(t), *t, *[prod(s[i+1:]) for i in order]])
        elif op in ("Gemm","MatMul"):
            assert not d.get("transB") and not d.get("transA")
            assert shapes[xs[1]][:-2] == s[:-2]
            emit(16, [s[-2], s[-1], t[-1], int(len(xs)==3)], xs)
        elif op in ("Softmax","ReduceMean","GlobalAveragePool"):
            axis = d.get("axis", -1) % len(s)
            width, step = (prod(s[2:]),1) if op == "GlobalAveragePool" else (s[axis],prod(s[axis+1:]))
            emit(17 if op == "Softmax" else 18, [width,step], count=size(a)//width)
        elif op == "Resize":
            assert d["mode"] == b"nearest" and t[2] % s[2] == t[3] % s[3] == 0
            emit(19, [*s[2:], *t[2:], t[2]//s[2], t[3]//s[3]])
        elif op in ("MaxPool","AveragePool"):
            emit(20 if op == "MaxPool" else 21, [*s[2:],*t[2:],*d["kernel_shape"],*d["strides"],*d["pads"][:2]])
        else:
            raise ValueError(op)
    plan = dict(input=size(src), output=size(out), offset=ref(out), arena=arena,
                weights=len(data)//4, ops=ops)
    dst.with_suffix(".bin").write_bytes(data)
    dst.with_suffix(".graph").write_text(json.dumps(plan, separators=(",", ":")))
    print(dst.name, len(ops), arena, len(data))


if __name__ == "__main__":
    from pathlib import Path
    import sys
    for model in Path(sys.argv[1]).glob("*.onnx"):
        compile_graph(model, model)
