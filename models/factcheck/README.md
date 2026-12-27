# Fact-check model

`model.onnx` is a converted copy of
[dleemiller/finecat-nli-v2-s](https://huggingface.co/dleemiller/finecat-nli-v2-s)
(revision `e020cbf`), a small language model for natural language inference.
It reads a passage and a statement and gives three chances: the passage
**supports** the statement, says **nothing** about it, or **contradicts** it.

| | |
|---|---|
| Original | Lee Miller, based on [ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m) |
| Licence | Apache 2.0, see [LICENSE](LICENSE) |
| Changed here | Converted from PyTorch to ONNX, weights stored as 8-bit numbers: 274 MB became 71 MB |
| Not changed | It was not trained further |

`../convert.py` makes these files again from the original.
