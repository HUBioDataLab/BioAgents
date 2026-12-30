"""Molecular representation and scoring with SELFormer chemical language models.

SELFormer is a RoBERTa-based language model pretrained on SELFIES strings of
small molecules. Like :mod:`biokit.esm`, the model is loaded lazily once per
instance and runs inference in batches so callers never pay per-molecule
reload or single-item forward-pass overhead.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from biokit.chem import canonical

if TYPE_CHECKING:
    from collections.abc import Sequence


logger = logging.getLogger(__name__)

#: Checkpoint aliases. Full SELFormer is the default; SELFormer-Lite is smaller
#: and faster on CPU-only runs or smoke tests.
MODELS: dict[str, str] = {
    "selformer": "HUBioDataLab/SELFormer",
    "selformer-lite": "HUBioDataLab/SELFormer-Lite",
}

Pooling = Literal["mean", "cls"]

#: Pinned Hub revisions (commit SHAs). Pin every entry in MODELS before merging
#: so Hub updates cannot silently change downstream outputs.
REVISIONS = {
    "HUBioDataLab/SELFormer": "177d98b158e999a6cb7fc9743dbfe1e8a17c57e5",
    "HUBioDataLab/SELFormer-Lite": "9cb00ca24cdd7211da74b1708f5999dd56dcfcbd",
}

#: Maximum token length accepted by the RoBERTa positional embeddings.
MAX_TOKENS = 512

DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class MoleculeEmbedding:
    """One molecule encoded by SELFormer.

    Attributes:
        smiles: Input SMILES string.
        selfies: SELFIES representation passed to the tokenizer.
        embedding: 1-D pooled hidden-state vector from the model.
    """

    smiles: str
    selfies: str
    embedding: np.ndarray

    @property
    def dim(self) -> int:
        """Dimensionality of the embedding vector."""
        return int(self.embedding.shape[0])

    def as_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary for results tables."""
        return {
            "smiles": self.smiles,
            "selfies": self.selfies,
            "dim": self.dim,
            "embedding": self.embedding.tolist(),
        }


def smiles_to_selfies(smiles: str, *, canonicalize: bool = True) -> str:
    """Convert a SMILES string into its SELFIES representation."""
    # selfies does not ship PEP 561 type stubs.
    import selfies as sf  # type: ignore[import-untyped]

    text = str(smiles).strip()
    if not text:
        raise ValueError("smiles must be a non-empty string")
    if canonicalize:
        canon = canonical(text)
        if not canon:
            raise ValueError(f"invalid SMILES: {smiles!r}")
        text = canon
    try:
        encoded = sf.encoder(text)
    except sf.EncoderError as exc:
        raise ValueError(f"could not encode SMILES to SELFIES: {smiles!r}") from exc
    if not encoded:
        raise ValueError(f"could not encode SMILES to SELFIES: {smiles!r}")
    return str(encoded)


def selfies_to_smiles(selfies_str: str) -> str:
    """Decode a SELFIES string back to a SMILES string"""
    import selfies as sf

    clean = str(selfies_str).strip()
    if not clean:
        raise ValueError("selfies_str must be a non-empty string")
    decoded = sf.decoder(clean)
    if not decoded:
        raise ValueError(f"could not decode SELFIES: {selfies_str!r}")
    return str(decoded)


class SelformerEncoder:
    """Batched molecular inference with a SELFormer language model.

    The model is loaded once, on first use, and reused across calls.
    """

    def __init__(
        self,
        model: str = "selformer",
        *,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = MAX_TOKENS,
    ) -> None:
        self.model_name = MODELS.get(str(model).strip().lower(), model)
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(2, min(int(max_length), MAX_TOKENS))
        self._device = device
        self._model: Any = None
        self._tokenizer: Any = None

    # -- loading --------------------------------------------------------

    @property
    def device(self) -> str:
        """Target compute device (``cuda`` when available, otherwise ``cpu``)."""
        if self._device is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            if self._device == "cpu":
                logger.info("No usable CUDA device; running SELFormer on CPU.")
        return self._device

    def load(self) -> None:
        """Load tokenizer and model weights if they are not loaded yet."""
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        revision = os.getenv("BIOKIT_SELFORMER_REVISION") or REVISIONS.get(self.model_name, "main")
        logger.info("loading %s (%s) on %s", self.model_name, revision[:8], self.device)
        # Revision is explicitly pinned via revision= below.
        self._tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
            self.model_name, revision=revision
        )

        # Revision is explicitly pinned via revision= below.
        model = AutoModel.from_pretrained(  # nosec B615
            self.model_name, revision=revision
        )
        self._model = model.to(self.device).eval()

    # -- encoding ------------------------------------------------------
    @staticmethod
    def _prepare(molecules: Sequence[str], *, already_selfies: bool) -> list[str]:
        """Validate and convert input string to tokenizer ready SELFIES."""
        prepared: list[str] = []
        for item in molecules:
            if already_selfies:
                seq = str(item).strip()
                if not seq:
                    raise ValueError("selfies entry must be non-empty")
            else:
                seq = smiles_to_selfies(item)
            prepared.append(seq)
        return prepared

    @staticmethod
    def _pool(hidden: Any, attention_mask: Any, pooling: Pooling) -> Any:
        """Collapse per-token hidden states (B,L,D) into one vector per molecule (B,D)
        using cls selection or padding-masked mean pooling."""
        if pooling == "cls":
            return hidden[:, 0, :]
        if pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            return summed / counts
        raise ValueError(f"unsupported pooling {pooling!r}; expected 'mean' or 'cls'")

    def embed(
        self, molecules: Sequence[str], *, pooling: Pooling = "mean", already_selfies: bool = False
    ) -> np.ndarray:
        """Compute SELFormer embeddings of shape ( len(molecules), hidden_size)"""
        import torch

        if not molecules:
            raise ValueError("embed requires at least one molecule")
        if pooling not in ("mean", "cls"):
            raise ValueError(f"unsupported pooling {pooling!r}; expected 'mean' or 'cls'")

        prepared = self._prepare(molecules, already_selfies=already_selfies)
        self.load()
        tokenizer, model = self._tokenizer, self._model
        chunks: list[np.ndarray] = []
        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start : start + self.batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            ids = encoded["input_ids"].to(self.device)
            attention = encoded["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = model(input_ids=ids, attention_mask=attention)
                pooled = self._pool(outputs.last_hidden_state, attention, pooling)
                chunks.append(pooled.float().cpu().numpy())
        return np.vstack(chunks).astype(np.float32, copy=False)

    def similarity(
        self,
        query: str,
        candidates: Sequence[str],
        *,
        pooling: Pooling = "mean",
        already_selfies: bool = False,
    ) -> np.ndarray:
        """Cosine similarity between query and each molecule in candidates."""
        if not candidates:
            raise ValueError("similarity requires at least one candidate")
        vectors = self.embed([query, *candidates], pooling=pooling, already_selfies=already_selfies)

        q = vectors[0]
        c = vectors[1:]
        q_norm = max(float(np.linalg.norm(q)), 1e-12)
        c_norms = np.maximum(np.linalg.norm(c, axis=1), 1e-12)

        raw = (c @ q) / (c_norms * q_norm)
        return np.asarray(np.clip(raw, -1.0, 1.0), dtype=np.float32)
