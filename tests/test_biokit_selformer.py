"""Offline unit tests for biokit.selformer."""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

import biokit.selformer as selformer_mod
from biokit.selformer import (
    DEFAULT_BATCH_SIZE,
    MAX_TOKENS,
    MODELS,
    REVISIONS,
    MoleculeEmbedding,
    SelformerEncoder,
    selfies_to_smiles,
    smiles_to_selfies,
)


class _FakeEncoderError(Exception):
    pass


def _install_fake_selfies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a deterministic fake selfies module for offline tests."""
    mapping = {
        "CCO": "[C][C][O]",
        "c1ccccc1": "[C][=C][C][=C][C][=C][Ring1][=Branch1]",
        "CC": "[C][C]",
        "CCC": "[C][C][C]",
    }
    reverse = {v: k for k, v in mapping.items()}

    def encoder(smiles: str) -> str:
        if smiles == "FAIL_ENCODE":
            raise _FakeEncoderError("boom")
        if smiles == "EMPTY_ENCODE":
            return ""
        return mapping.get(smiles, f"[{smiles}]")

    def decoder(text: str) -> str:
        if text == "EMPTY_DECODE":
            return ""
        return reverse.get(text, "C")

    mod = types.SimpleNamespace(
        EncoderError=_FakeEncoderError,
        encoder=encoder,
        decoder=decoder,
    )
    monkeypatch.setitem(sys.modules, "selfies", mod)


class _FakeTokenizer:
    """Tokenizer that pads shorter sequences and records calls."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        texts: list[str],
        *,
        return_tensors: str,
        padding: bool,
        truncation: bool,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        assert padding is True
        assert truncation is True
        self.calls.append({"texts": list(texts), "max_length": max_length})

        # Encode each string as [CLS, token_1..token_k] padded to max length.
        lengths = [min(max(2, len(t) // 3 + 1), max_length) for t in texts]
        width = max(lengths)
        ids = torch.zeros((len(texts), width), dtype=torch.long)
        mask = torch.zeros((len(texts), width), dtype=torch.long)
        for row, (text, length) in enumerate(zip(texts, lengths, strict=True)):
            base = float(sum(ord(ch) for ch in text) % 7 + 1)
            ids[row, 0] = int(base)
            for col in range(1, length):
                ids[row, col] = int(base) + col
            mask[row, :length] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _FakeModel:
    """Model returning deterministic hidden states with huge values at pads."""

    def __init__(self, hidden_size: int = 4) -> None:
        self.hidden_size = hidden_size
        self.device = "cpu"
        self.is_eval = False

    def to(self, device: str) -> _FakeModel:
        self.device = device
        return self

    def eval(self) -> _FakeModel:
        self.is_eval = True
        return self

    def __call__(
        self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> types.SimpleNamespace:
        batch, seq_len = input_ids.shape
        hidden = torch.zeros((batch, seq_len, self.hidden_size), dtype=torch.float32)
        for b in range(batch):
            for t in range(seq_len):
                if attention_mask[b, t].item() == 0:
                    # Huge sentinel value: catches bugs that ignore attention_mask.
                    hidden[b, t] = 9999.0
                else:
                    val = float(input_ids[b, t].item())
                    hidden[b, t] = torch.tensor(
                        [val, val * 2.0, val + 1.0, 1.0], dtype=torch.float32
                    )
        return types.SimpleNamespace(last_hidden_state=hidden)


def _install_fake_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_FakeTokenizer, _FakeModel, list[tuple[str, str, str]]]:
    """Install fake AutoTokenizer and AutoModel and record from_pretrained calls."""
    tokenizer = _FakeTokenizer()
    model = _FakeModel()
    loaded: list[tuple[str, str, str]] = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name: str, *, revision: str) -> _FakeTokenizer:
            loaded.append(("tokenizer", name, revision))
            return tokenizer

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(name: str, *, revision: str) -> _FakeModel:
            loaded.append(("model", name, revision))
            return model

    fake_tf = types.SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoModel=FakeAutoModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    return tokenizer, model, loaded


# -- Data model & SMILES / SELFIES conversion tests ---------------------


def test_molecule_embedding_dim_and_as_dict() -> None:
    vec = np.array([1.5, -2.0, 0.25], dtype=np.float32)
    item = MoleculeEmbedding(smiles="CCO", selfies="[C][C][O]", embedding=vec)

    assert item.dim == 3
    assert item.as_dict() == {
        "smiles": "CCO",
        "selfies": "[C][C][O]",
        "dim": 3,
        "embedding": [1.5, -2.0, 0.25],
    }


def test_smiles_to_selfies_canonicalizes_and_encodes(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_selfies(monkeypatch)
    monkeypatch.setattr(selformer_mod, "canonical", lambda s: "CCO" if s == "OCC" else None)

    assert smiles_to_selfies("OCC") == "[C][C][O]"
    assert smiles_to_selfies("CCO", canonicalize=False) == "[C][C][O]"


def test_smiles_to_selfies_rejects_bad_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_selfies(monkeypatch)
    monkeypatch.setattr(selformer_mod, "canonical", lambda s: None if s == "BAD" else s)

    with pytest.raises(ValueError, match="non-empty"):
        smiles_to_selfies("   ")
    with pytest.raises(ValueError, match="invalid SMILES"):
        smiles_to_selfies("BAD")
    with pytest.raises(ValueError, match="could not encode"):
        smiles_to_selfies("FAIL_ENCODE", canonicalize=False)
    with pytest.raises(ValueError, match="could not encode"):
        smiles_to_selfies("EMPTY_ENCODE", canonicalize=False)


def test_selfies_to_smiles_roundtrip_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_selfies(monkeypatch)

    assert selfies_to_smiles("[C][C][O]") == "CCO"
    with pytest.raises(ValueError, match="non-empty"):
        selfies_to_smiles(" ")
    with pytest.raises(ValueError, match="could not decode"):
        selfies_to_smiles("EMPTY_DECODE")


# -- Encoder loading & config tests -------------------------------------


def test_init_aliases_and_clamping() -> None:
    enc = SelformerEncoder("SELFORMER-LITE", batch_size=0, max_length=9999)
    assert enc.model_name == MODELS["selformer-lite"]
    assert enc.batch_size == 1
    assert enc.max_length == MAX_TOKENS

    custom = SelformerEncoder("org/custom-model", max_length=1)
    assert custom.model_name == "org/custom-model"
    assert custom.max_length == 2


def test_device_detection_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert SelformerEncoder().device == "cpu"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert SelformerEncoder().device == "cuda"

    assert SelformerEncoder(device="cpu").device == "cpu"


def test_load_uses_revision_env_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _, model, loaded = _install_fake_transformers(monkeypatch)
    monkeypatch.setenv("BIOKIT_SELFORMER_REVISION", "deadbeef1234")

    enc = SelformerEncoder("selformer", device="cpu")
    with caplog.at_level(logging.INFO, logger="biokit.selformer"):
        enc.load()
        enc.load()

    assert loaded == [
        ("tokenizer", MODELS["selformer"], "deadbeef1234"),
        ("model", MODELS["selformer"], "deadbeef1234"),
    ]
    assert f"loading {MODELS['selformer']} (deadbeef) on cpu" in caplog.text
    assert model.is_eval is True
    assert model.device == "cpu"


# -- Embedding & pooling tests ------------------------------------------


def test_embed_mean_pooling_ignores_padding_and_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_selfies(monkeypatch)
    tokenizer, _, _ = _install_fake_transformers(monkeypatch)
    monkeypatch.setattr(selformer_mod, "canonical", lambda s: s)

    enc = SelformerEncoder("selformer", device="cpu", batch_size=2, max_length=64)
    # Mix short and long SELFIES in the same batch to force padding.
    mols = ["CC", "c1ccccc1", "CCO"]
    out = enc.embed(mols, pooling="mean")

    assert out.shape == (3, 4)
    assert out.dtype == np.float32
    assert len(tokenizer.calls) == 2
    assert tokenizer.calls[0]["max_length"] == 64
    # No padded 9999.0 values should leak into the pooled embeddings.
    assert np.all(out < 100.0)
    # Column 3 is always 1.0 on non-padded tokens, so its masked mean must be 1.0.
    np.testing.assert_allclose(out[:, 3], np.ones(3, dtype=np.float32))


def test_embed_cls_pooling_and_already_selfies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer, _, _ = _install_fake_transformers(monkeypatch)

    enc = SelformerEncoder("selformer", device="cpu")
    out = enc.embed(["[C][C][O]", "[C][C]"], pooling="cls", already_selfies=True)

    assert out.shape == (2, 4)
    assert tokenizer.calls[0]["texts"] == ["[C][C][O]", "[C][C]"]
    # CLS token has col1 == 2 * col0 in _FakeModel.
    np.testing.assert_allclose(out[:, 1], out[:, 0] * 2.0)


def test_embed_validation_fails_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, loaded = _install_fake_transformers(monkeypatch)
    enc = SelformerEncoder("selformer", device="cpu")
    bad_pooling: Any = "max"

    with pytest.raises(ValueError, match="at least one molecule"):
        enc.embed([])
    with pytest.raises(ValueError, match="unsupported pooling"):
        enc.embed(["CCO"], pooling=bad_pooling)
    with pytest.raises(ValueError, match="non-empty"):
        enc.embed(["  "], already_selfies=True)
    with pytest.raises(ValueError, match="unsupported pooling"):
        SelformerEncoder._pool(torch.zeros((1, 2, 4)), torch.ones((1, 2)), bad_pooling)

    assert loaded == []


def test_similarity_returns_cosine_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_selfies(monkeypatch)
    _install_fake_transformers(monkeypatch)
    monkeypatch.setattr(selformer_mod, "canonical", lambda s: s)

    enc = SelformerEncoder("selformer", device="cpu")
    scores = enc.similarity("CCO", ["CCO", "c1ccccc1"])

    assert scores.shape == (2,)
    assert scores.dtype == np.float32
    assert scores[0] == pytest.approx(1.0, abs=1e-5)
    assert -1.0 <= float(scores[1]) <= 1.0

    with pytest.raises(ValueError, match="at least one candidate"):
        enc.similarity("CCO", [])


def test_load_uses_revisions_dict_and_main_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, loaded = _install_fake_transformers(monkeypatch)
    monkeypatch.delenv("BIOKIT_SELFORMER_REVISION", raising=False)
    monkeypatch.setitem(selformer_mod.REVISIONS, MODELS["selformer"], "abc123456789")

    SelformerEncoder("selformer", device="cpu").load()
    SelformerEncoder("org/unpinned", device="cpu").load()

    assert loaded == [
        ("tokenizer", MODELS["selformer"], "abc123456789"),
        ("model", MODELS["selformer"], "abc123456789"),
        ("tokenizer", "org/unpinned", "main"),
        ("model", "org/unpinned", "main"),
    ]


def test_init_defaults_whitespace_and_zero_mask_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_selfies(monkeypatch)
    tokenizer, _, _ = _install_fake_transformers(monkeypatch)
    monkeypatch.setattr(selformer_mod, "canonical", lambda s: "CCO" if s == "OCC" else s)

    default_enc = SelformerEncoder()
    assert default_enc.model_name == MODELS["selformer"]
    assert default_enc.batch_size == DEFAULT_BATCH_SIZE
    assert default_enc.max_length == MAX_TOKENS

    assert smiles_to_selfies("  OCC  ") == "[C][C][O]"
    assert selfies_to_smiles("  [C][C][O]  ") == "CCO"

    enc = SelformerEncoder("selformer", device="cpu")
    enc.embed(["  [C][C][O]  "], pooling="cls", already_selfies=True)
    assert tokenizer.calls[0]["texts"] == ["[C][C][O]"]

    # All-zero attention mask must not produce NaN (tests clamp(min=1.0)).
    pooled = SelformerEncoder._pool(
        torch.ones((1, 2, 3), dtype=torch.float32),
        torch.zeros((1, 2), dtype=torch.long),
        "mean",
    )
    assert torch.all(pooled == 0.0)


def test_similarity_exact_geometry_and_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    enc = SelformerEncoder("selformer", device="cpu")
    seen: list[tuple[list[str], str, bool]] = []

    def fake_embed(
        molecules: list[str], *, pooling: str = "mean", already_selfies: bool = False
    ) -> np.ndarray:
        seen.append((list(molecules), pooling, already_selfies))
        return np.array(
            [[2.0, 0.0], [2.0, 0.0], [0.0, 3.0], [-5.0, 0.0], [0.0, 0.0]],
            dtype=np.float32,
        )

    monkeypatch.setattr(enc, "embed", fake_embed)
    scores = enc.similarity("Q", ["A", "B", "C", "Z"], pooling="cls", already_selfies=True)

    assert seen == [(["Q", "A", "B", "C", "Z"], "cls", True)]
    np.testing.assert_allclose(scores, np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32), atol=1e-6)

    # Zero-norm query must not divide by zero or return NaN.
    monkeypatch.setattr(
        enc,
        "embed",
        lambda *_a, **_kw: np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
    )
    zero_scores = enc.similarity("Q", ["A"])
    np.testing.assert_allclose(zero_scores, np.array([0.0], dtype=np.float32), atol=1e-6)


def test_every_model_has_pinned_revision() -> None:
    for alias, repo_id in MODELS.items():
        assert repo_id in REVISIONS, f"{alias} ({repo_id}) is missing from REVISIONS"
        rev = REVISIONS[repo_id]
        assert len(rev) == 40
        assert all(ch in "0123456789abcdef" for ch in rev)


def test_load_uses_pinned_revision_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, loaded = _install_fake_transformers(monkeypatch)
    monkeypatch.delenv("BIOKIT_SELFORMER_REVISION", raising=False)

    enc = SelformerEncoder("selformer", device="cpu")
    enc.load()

    expected = REVISIONS[MODELS["selformer"]]
    assert loaded == [
        ("tokenizer", MODELS["selformer"], expected),
        ("model", MODELS["selformer"], expected),
    ]
