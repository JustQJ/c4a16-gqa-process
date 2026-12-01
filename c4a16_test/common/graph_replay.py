"""Fixed-output ACLGraph capture and verified replay."""

import torch


def poison(outputs):
    for tensor in outputs:
        tensor.fill_(torch.nan)


def capture(call):
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            call()
    except BaseException:
        graph.reset()
        raise
    return graph


def compare_replays(graph, outputs, eager, repeats):
    for replay in range(repeats):
        poison(outputs)
        graph.replay()
        torch.npu.synchronize()
        for name, actual, expected in zip(("Attention", "LSE"), outputs, eager):
            if not torch.equal(actual, expected):
                raise AssertionError(f"ACLGraph replay {replay + 1} {name} differs from eager")


def run_accuracy(call, outputs, mode, replays):
    poison(outputs)
    call()
    torch.npu.synchronize()
    if mode == "graph":
        eager = tuple(x.clone() for x in outputs)
        torch.npu.synchronize()
        graph = capture(call)
        try:
            compare_replays(graph, outputs, eager, replays)
        finally:
            graph.reset()
    return tuple(out.cpu() for out in outputs)
