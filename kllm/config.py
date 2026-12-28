from dataclasses import asdict, dataclass
import json
from pathlib import Path

@dataclass
class ModelConfig:
    vocab_size: int
    dim: int = 128
    layers: int = 2
    heads: int = 4
    seq_len: int = 128
    dropout: float = 0.0

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
