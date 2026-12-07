"""Protein language-model scoring of point mutations.

Benchmark task 4 asked for the least-fit substitutions across a binding pocket.
The previous implementation scored **3 of 190 variants in 262 seconds** and
then gave up: one LLM tool call per variant, each one re-tokenising the whole
protein and running a separate forward pass over a 650M-parameter model.

The fix is not a faster model. It is that masked-marginal scoring is naturally
batched — one forward pass per *masked position* gives the log-probability of
every amino acid at that position at once, so a full 19-substitution saturation
scan of a 10-residue pocket is 10 forward passes, not 190.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

logger = logging.getLogger(__name__)

#: The 20 standard amino acids, in the order results are reported.
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

#: Checkpoint aliases. ESM-1b is the model published variant-effect benchmarks
#: use, so it is the default; the small ESM-2 models exist for smoke tests.
MODELS = {
    "esm1b": "facebook/esm1b_t33_650M_UR50S",
    "esm2": "facebook/esm2_t33_650M_UR50D",
    "esm2-small": "facebook/esm2_t12_35M_UR50D",
    "esm2-tiny": "facebook/esm2_t6_8M_UR50D",
}

#: Pinned Hub revisions. An unpinned ref lets the Hub serve different weights
#: later, which would silently change every score in a published table.
REVISIONS = {
    "facebook/esm1b_t33_650M_UR50S": "7b37824baec4d3658e1df7479222a7c79b465b76",
    "facebook/esm2_t33_650M_UR50D": "08e4846e537177426273712802403f7ba8261b6c",
    "facebook/esm2_t12_35M_UR50D": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
    "facebook/esm2_t6_8M_UR50D": "c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
}

#: ESM-1b has 1024 learned positions, two of which are <cls> and <eos>.
MAX_RESIDUES = 1022

DEFAULT_BATCH_SIZE = 8


@dataclass(frozen=True)
class Variant:
    """One scored point substitution.

    Attributes:
        score: Masked-marginal log-ratio ``log p(mutant) - log p(wild type)``.
            Negative means the model finds the substitution less likely than
            the residue nature chose — the conventional proxy for lost fitness.
    """

    wild_type: str
    position: int
    mutant: str
    score: float

    @property
    def name(self) -> str:
        """HGVS-style short name, e.g. ``K45A``."""
        return f"{self.wild_type}{self.position}{self.mutant}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant": self.name,
            "wild_type": self.wild_type,
            "position": self.position,
            "mutant": self.mutant,
            "score": self.score,
        }


def parse_variant(text: str) -> tuple[str, int, str]:
    """Parse ``K45A`` into ``("K", 45, "A")``."""
    token = str(text).strip().upper()
    if len(token) < 3 or token[0] not in AMINO_ACIDS or token[-1] not in AMINO_ACIDS:
        raise ValueError(f"{text!r} is not a variant like K45A")
    try:
        position = int(token[1:-1])
    except ValueError:
        raise ValueError(f"{text!r} is not a variant like K45A") from None
    return token[0], position, token[-1]


class EsmScorer:
    """Batched masked-marginal scoring with an ESM masked language model.

    The model is loaded once, on first use, and reused for every call — the
    previous per-tool-call design reloaded 650M parameters each time.
    """

    def __init__(
        self,
        model: str = "esm1b",
        *,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self.model_name = MODELS.get(str(model).strip().lower(), model)
        self.batch_size = max(1, int(batch_size))
        self._device = device
        self._model: Any = None
        self._tokenizer: Any = None

    # -- loading --------------------------------------------------------

    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            if self._device == "cpu":
                logger.info("No usable CUDA device; scoring on CPU.")
        return self._device

    def load(self) -> None:
        """Load weights if they are not loaded yet."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        revision = os.getenv("BIOKIT_ESM_REVISION") or REVISIONS.get(self.model_name, "main")
        logger.info("loading %s (%s) on %s", self.model_name, revision[:8], self.device)
        # Revision is explicitly pinned via revision= below.
        self._tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
            self.model_name, revision=revision
        )
        # Revision is explicitly pinned via revision= below.
        model = AutoModelForMaskedLM.from_pretrained(  # nosec B615
            self.model_name, revision=revision
        )
        self._model = model.to(self.device).eval()
        torch.set_grad_enabled(False)

    # -- scoring --------------------------------------------------------

    @staticmethod
    def _window(sequence: str, position: int) -> tuple[str, int]:
        """Crop a long sequence to a window centred on a 1-based *position*.

        Returns ``(subsequence, offset)`` where ``offset`` is how many residues
        were dropped from the front. Models with learned positional embeddings
        cannot see past their limit at all, so a silent truncation from the
        start would score a pocket residue using the wrong context.
        """
        if len(sequence) <= MAX_RESIDUES:
            return sequence, 0
        half = MAX_RESIDUES // 2
        start = min(max(0, position - half), len(sequence) - MAX_RESIDUES)
        return sequence[start : start + MAX_RESIDUES], start

    def masked_marginals(self, sequence: str, positions: Sequence[int]) -> np.ndarray:
        """Log-probabilities of every amino acid at each requested position.

        Args:
            sequence: One-letter protein sequence.
            positions: 1-based residue positions.

        Returns:
            Array of shape ``(len(positions), 20)``, columns ordered as
            :data:`AMINO_ACIDS`, holding log-softmax values.
        """
        import torch

        clean = str(sequence).strip().upper()
        if not clean:
            raise ValueError("masked_marginals needs a non-empty sequence")
        for position in positions:
            if not 1 <= position <= len(clean):
                raise ValueError(f"position {position} is outside the sequence (1..{len(clean)})")
        if not positions:
            return np.zeros((0, len(AMINO_ACIDS)), dtype=np.float32)

        self.load()
        tokenizer, model = self._tokenizer, self._model
        column_ids = [tokenizer.convert_tokens_to_ids(aa) for aa in AMINO_ACIDS]

        out = np.zeros((len(positions), len(AMINO_ACIDS)), dtype=np.float32)
        order = list(enumerate(positions))
        for start in range(0, len(order), self.batch_size):
            chunk = order[start : start + self.batch_size]
            rows = []
            mask_at = []
            for _, position in chunk:
                window, offset = self._window(clean, position)
                rows.append(window)
                # +1 for the leading <cls> token.
                mask_at.append(position - offset)
            encoded = tokenizer(rows, return_tensors="pt", padding=True)
            ids = encoded["input_ids"].clone()
            for row, index in enumerate(mask_at):
                ids[row, index] = tokenizer.mask_token_id
            ids = ids.to(self.device)
            attention = encoded["attention_mask"].to(self.device)

            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=attention).logits
            log_probs = torch.log_softmax(logits, dim=-1)
            for row, (slot, _) in enumerate(chunk):
                picked = log_probs[row, mask_at[row], column_ids]
                out[slot] = picked.float().cpu().numpy()
        return out

    def score_variants(self, sequence: str, variants: Iterable[str]) -> list[Variant]:
        """Score explicit substitutions such as ``["K45A", "D60N"]``.

        Every distinct position is masked exactly once, however many mutants
        are asked for at it.

        Raises:
            ValueError: when a variant's stated wild-type residue is not the
                one at that position. Silently scoring it anyway is how a table
                of "fitness" ends up describing a different protein.
        """
        clean = str(sequence).strip().upper()
        parsed = [parse_variant(text) for text in variants]
        for wild_type, position, _ in parsed:
            if not 1 <= position <= len(clean):
                raise ValueError(f"position {position} is outside the sequence")
            actual = clean[position - 1]
            if actual != wild_type:
                raise ValueError(
                    f"variant {wild_type}{position} disagrees with the sequence, "
                    f"which has {actual} at position {position}"
                )

        positions = sorted({position for _, position, _ in parsed})
        marginals = self.masked_marginals(clean, positions)
        row_of = {position: index for index, position in enumerate(positions)}
        column_of = {aa: index for index, aa in enumerate(AMINO_ACIDS)}

        scored: list[Variant] = []
        for wild_type, position, mutant in parsed:
            row = marginals[row_of[position]]
            scored.append(
                Variant(
                    wild_type=wild_type,
                    position=position,
                    mutant=mutant,
                    score=float(row[column_of[mutant]] - row[column_of[wild_type]]),
                )
            )
        return scored

    def saturation_scan(self, sequence: str, positions: Sequence[int]) -> list[Variant]:
        """Score all 19 substitutions at each position, sorted worst first.

        One forward pass per position covers all 19 — the shape task 4 needed
        and the previous tool could not express.
        """
        clean = str(sequence).strip().upper()
        marginals = self.masked_marginals(clean, positions)
        column_of = {aa: index for index, aa in enumerate(AMINO_ACIDS)}

        scored: list[Variant] = []
        for index, position in enumerate(positions):
            row = marginals[index]
            wild_type = clean[position - 1]
            if wild_type not in column_of:
                logger.warning("skipping non-standard residue %s at %d", wild_type, position)
                continue
            reference = row[column_of[wild_type]]
            for mutant in AMINO_ACIDS:
                if mutant == wild_type:
                    continue
                scored.append(
                    Variant(
                        wild_type=wild_type,
                        position=position,
                        mutant=mutant,
                        score=float(row[column_of[mutant]] - reference),
                    )
                )
        return sorted(scored, key=lambda v: (v.score, v.position, v.mutant))

    def worst_mutations(
        self, sequence: str, positions: Sequence[int], *, count: int = 10
    ) -> list[Variant]:
        """The *count* least-tolerated substitutions over *positions*."""
        if count <= 0:
            raise ValueError("count must be positive")
        return self.saturation_scan(sequence, positions)[:count]
