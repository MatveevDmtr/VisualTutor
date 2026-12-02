from pathlib import Path
from threading import Lock


class Embeddings:
    """Local multilingual E5 ONNX inference with the model's retrieval prefixes."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = Lock()
        self._runtime = None

    def encode(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        prefix = "query: " if query else "passage: "
        with self.lock:
            if self._runtime is None:
                tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
                tokenizer.enable_truncation(max_length=512)
                tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                model = ort.InferenceSession(
                    str(self.path / "model_quantized.onnx"),
                    options,
                    providers=["CPUExecutionProvider"],
                )
                self._runtime = tokenizer, model
            tokenizer, model = self._runtime
            vectors = []
            for start in range(0, len(texts), 8):
                batch = tokenizer.encode_batch([prefix + text for text in texts[start : start + 8]])
                mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
                values = {
                    "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(mask),
                }
                result = model.run(None, {p.name: values[p.name] for p in model.get_inputs()})[0]
                weights = mask[..., None]
                pooled = (result * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1)
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
                vectors.extend(pooled.tolist())
            return vectors
