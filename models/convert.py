"""Makes the small fact-check model that Nexus runs on a normal processor.

Downloads the original model (PyTorch, 32-bit), converts it to ONNX and
stores its weights as 8-bit numbers. That makes it about 4 times smaller,
so it fits on a free server. Nexus itself does not need this script or
PyTorch: the result is already in models/factcheck/.

    pip install torch transformers onnx onnxscript onnxruntime
    python models/convert.py
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from onnxruntime import InferenceSession
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SOURCE = "dleemiller/finecat-nli-v2-s"                       # Apache-2.0
REVISION = "e020cbfd14894585298519708a7a686226de73da"
OUT = Path(__file__).resolve().parent / "factcheck"
EXAMPLES = [("The store opens at 9 a.m. every day.", "The store opens at 7 a.m. on weekdays."),
            ("Eiffel Tower: The tower is 330 metres (1,083 ft) tall.", "The Eiffel Tower is 330 metres tall."),
            ("A researcher presented results at the conference.", "The presentation won the best paper award.")]


class Logits(torch.nn.Module):
    """The model with one plain output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def convert(source: str = SOURCE, revision: str | None = REVISION, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, revision=revision, attn_implementation="sdpa", dtype=torch.float32).eval()
    batch = tokenizer([p for p, _ in EXAMPLES], [h for _, h in EXAMPLES], return_tensors="pt", padding=True)
    inputs = (batch["input_ids"], batch["attention_mask"])
    with torch.no_grad():
        expected = torch.softmax(model(*inputs).logits, dim=1).numpy()

    with tempfile.TemporaryDirectory() as folder:
        full, ready = Path(folder) / "full.onnx", Path(folder) / "ready.onnx"
        size = {0: torch.export.Dim("batch", min=1, max=64), 1: torch.export.Dim("tokens", min=2, max=2048)}
        torch.onnx.export(Logits(model), inputs, str(full), input_names=["input_ids", "attention_mask"],
                          output_names=["logits"], dynamic_shapes=(size, size), opset_version=20,
                          dynamo=True, external_data=False)
        quant_pre_process(str(full), str(ready), skip_symbolic_shape=True)
        # 7-bit range: the same results on processors with and without VNNI instructions
        quantize_dynamic(str(ready), str(out / "model.onnx"), weight_type=QuantType.QInt8,
                         per_channel=True, reduce_range=True)
        if "--keep-full" in sys.argv:
            shutil.copy2(full, out / "full.onnx")
    tokenizer.backend_tokenizer.save(str(out / "tokenizer.json"))

    session = InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    logits = session.run(None, {"input_ids": inputs[0].numpy(), "attention_mask": inputs[1].numpy()})[0]
    small = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    print(f"{source} -> {(out / 'model.onnx').stat().st_size / 1e6:.0f} MB")
    print("chances of: supports, neutral, contradicts")
    for (passage, statement), a, b in zip(EXAMPLES, expected, small):
        print(f"  {statement[:44]:<46} original {np.round(a, 2)}   small {np.round(b, 2)}")


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    convert(*(names[0], None, Path(names[1])) if names else ())
