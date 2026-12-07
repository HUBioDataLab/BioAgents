"""Tests for biokit's ESM variant scoring.

The weights are stubbed: what is under test is the batching contract and the
guards, not whether ESM-1b is a good model. One test does load a tiny real
checkpoint, marked ``integration``.

The batching assertion is the point of the module. The benchmark run it
replaces scored 3 of 190 variants in 262 seconds because every variant was one
tool call and one forward pass.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from biokit.esm import AMINO_ACIDS, MAX_RESIDUES, EsmScorer, Variant, parse_variant

SEQUENCE = "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRL"


class _Tokenizer:
    """A minimal ESM-like tokenizer: <cls> residues <eos>."""

    mask_token_id = 32

    def __init__(self) -> None:
        self.vocab = {aa: index for index, aa in enumerate(AMINO_ACIDS, start=4)}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab[token]

    def __call__(self, rows: Any, return_tensors: str = "pt", padding: bool = True) -> Any:
        if isinstance(rows, str):
            rows = [rows]
        width = max(len(row) for row in rows) + 2
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        attention = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            ids[index, 0] = 1
            for offset, aa in enumerate(row, start=1):
                ids[index, offset] = self.vocab.get(aa, 3)
            ids[index, len(row) + 1] = 2
            attention[index, : len(row) + 2] = 1
        return {"input_ids": ids, "attention_mask": attention}


class _Model:
    """Returns deterministic logits and records how often it was called."""

    def __init__(self) -> None:
        self.forward_calls = 0
        self.rows_seen = 0

    def __call__(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        self.forward_calls += 1
        self.rows_seen += int(input_ids.shape[0])
        generator = torch.Generator().manual_seed(0)
        logits = torch.rand((input_ids.shape[0], input_ids.shape[1], 40), generator=generator)
        return type("Out", (), {"logits": logits})()


@pytest.fixture
def scorer() -> EsmScorer:
    client = EsmScorer("esm2-tiny", device="cpu", batch_size=4)
    client._tokenizer = _Tokenizer()
    client._model = _Model()
    return client


# -- variant parsing ----------------------------------------------------


def test_a_variant_parses_into_its_three_parts() -> None:
    assert parse_variant("K45A") == ("K", 45, "A")


def test_variant_parsing_is_case_insensitive() -> None:
    assert parse_variant(" k45a ") == ("K", 45, "A")


@pytest.mark.parametrize("bad", ["45A", "KA", "K45", "KxA", ""])
def test_malformed_variants_are_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="not a variant"):
        parse_variant(bad)


def test_a_variant_renders_its_hgvs_name() -> None:
    assert Variant("K", 45, "A", -1.5).name == "K45A"


def test_a_variant_flattens_for_a_results_table() -> None:
    row = Variant("K", 45, "A", -1.5).as_dict()
    assert row["variant"] == "K45A"
    assert row["score"] == -1.5


# -- masked marginals ---------------------------------------------------


def test_marginals_have_one_row_per_position_and_one_column_per_residue(
    scorer: EsmScorer,
) -> None:
    # Act
    marginals = scorer.masked_marginals(SEQUENCE, [5, 10, 20])

    # Assert
    assert marginals.shape == (3, len(AMINO_ACIDS))


def test_marginals_are_log_probabilities(scorer: EsmScorer) -> None:
    # Act
    marginals = scorer.masked_marginals(SEQUENCE, [5])

    # Assert — log-softmax over a 40-token vocabulary, so all negative.
    assert np.all(marginals < 0)


def test_a_position_outside_the_sequence_is_refused(scorer: EsmScorer) -> None:
    with pytest.raises(ValueError, match="outside the sequence"):
        scorer.masked_marginals(SEQUENCE, [len(SEQUENCE) + 1])


def test_position_zero_is_refused_because_positions_are_one_based(
    scorer: EsmScorer,
) -> None:
    with pytest.raises(ValueError, match="outside the sequence"):
        scorer.masked_marginals(SEQUENCE, [0])


def test_an_empty_sequence_is_refused(scorer: EsmScorer) -> None:
    with pytest.raises(ValueError, match="non-empty sequence"):
        scorer.masked_marginals("   ", [1])


def test_no_positions_means_no_work(scorer: EsmScorer) -> None:
    # Act
    marginals = scorer.masked_marginals(SEQUENCE, [])

    # Assert
    assert marginals.shape == (0, len(AMINO_ACIDS))
    assert scorer._model.forward_calls == 0


# -- the batching contract ----------------------------------------------


def test_positions_are_scored_in_batches_not_one_at_a_time(scorer: EsmScorer) -> None:
    # Arrange: 10 positions at batch_size 4.
    # Act
    scorer.masked_marginals(SEQUENCE, list(range(1, 11)))

    # Assert — ceil(10/4) == 3 forward passes, not 10.
    assert scorer._model.forward_calls == 3
    assert scorer._model.rows_seen == 10


def test_a_saturation_scan_costs_one_pass_per_position_not_per_variant(
    scorer: EsmScorer,
) -> None:
    # Arrange: the exact shape of benchmark task 4.
    positions = [5, 10, 15, 20]

    # Act
    variants = scorer.saturation_scan(SEQUENCE, positions)

    # Assert — 76 variants from a single batched pass.
    assert len(variants) == len(positions) * 19
    assert scorer._model.forward_calls == 1


def test_repeated_mutants_at_one_position_mask_that_position_once(
    scorer: EsmScorer,
) -> None:
    # Act
    scorer.score_variants(SEQUENCE, ["K6A", "K6D", "K6E", "K6G"])

    # Assert
    assert scorer._model.rows_seen == 1


# -- scoring ------------------------------------------------------------


def test_a_variant_disagreeing_with_the_sequence_is_refused(scorer: EsmScorer) -> None:
    # A table of "fitness" for a different protein is worse than no table.
    with pytest.raises(ValueError, match="disagrees with the sequence"):
        scorer.score_variants(SEQUENCE, ["A1G"])


def test_the_mismatch_error_names_the_residue_actually_there(scorer: EsmScorer) -> None:
    with pytest.raises(ValueError, match="has M at position 1"):
        scorer.score_variants(SEQUENCE, ["A1G"])


def test_a_variant_beyond_the_sequence_is_refused(scorer: EsmScorer) -> None:
    with pytest.raises(ValueError, match="outside the sequence"):
        scorer.score_variants(SEQUENCE, ["K999A"])


def test_scored_variants_keep_the_requested_order(scorer: EsmScorer) -> None:
    # Act
    variants = scorer.score_variants(SEQUENCE, ["K6A", "E2D"])

    # Assert
    assert [v.name for v in variants] == ["K6A", "E2D"]


def test_a_saturation_scan_never_scores_the_wild_type_against_itself(
    scorer: EsmScorer,
) -> None:
    for variant in scorer.saturation_scan(SEQUENCE, [5, 10]):
        assert variant.mutant != variant.wild_type


def test_a_saturation_scan_comes_back_worst_first(scorer: EsmScorer) -> None:
    scores = [v.score for v in scorer.saturation_scan(SEQUENCE, [5, 10])]
    assert scores == sorted(scores)


def test_worst_mutations_is_the_head_of_the_scan(scorer: EsmScorer) -> None:
    # Act
    scan = scorer.saturation_scan(SEQUENCE, [5, 10])
    worst = scorer.worst_mutations(SEQUENCE, [5, 10], count=5)

    # Assert
    assert [v.name for v in worst] == [v.name for v in scan[:5]]


def test_asking_for_no_mutations_is_refused(scorer: EsmScorer) -> None:
    with pytest.raises(ValueError, match="count must be positive"):
        scorer.worst_mutations(SEQUENCE, [5], count=0)


# -- long sequences -----------------------------------------------------


def test_a_short_sequence_is_not_cropped() -> None:
    assert EsmScorer._window(SEQUENCE, 5) == (SEQUENCE, 0)


def test_a_long_sequence_is_cropped_around_the_position_of_interest() -> None:
    # Arrange: truncating from the front would score the pocket with the wrong
    # context, and the model cannot see past its positional embeddings at all.
    sequence = "A" * 1500

    # Act
    window, offset = EsmScorer._window(sequence, 1400)

    # Assert
    assert len(window) == MAX_RESIDUES
    assert offset <= 1399 < offset + MAX_RESIDUES


def test_a_crop_near_the_start_stays_inside_the_sequence() -> None:
    window, offset = EsmScorer._window("A" * 1500, 3)
    assert offset == 0
    assert len(window) == MAX_RESIDUES


def test_a_crop_near_the_end_stays_inside_the_sequence() -> None:
    sequence = "A" * 1500
    window, offset = EsmScorer._window(sequence, 1500)
    assert offset + len(window) == len(sequence)


# -- device selection, weight loading, and non-standard residues --------


def test_device_picks_cuda_when_available_and_caches_the_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auto-detection must pick cuda on GPU hosts and cache it rather than
    re-probing CUDA on every batch."""
    # Arrange
    calls = 0

    def fake_is_available() -> bool:
        nonlocal calls
        calls += 1
        return True

    monkeypatch.setattr(torch.cuda, "is_available", fake_is_available)
    client = EsmScorer("esm2-tiny", device=None)

    # Act
    first = client.device
    second = client.device

    # Assert
    assert first == "cuda"
    assert second == "cuda"
    assert calls == 1


def test_device_falls_back_to_cpu_and_logs_when_cuda_is_absent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CPU fallback should be explicit in logs so slow runs are explainable."""
    # Arrange
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    client = EsmScorer("esm2-tiny", device=None)

    # Act
    with caplog.at_level("INFO", logger="biokit.esm"):
        chosen = client.device

    # Assert
    assert chosen == "cpu"
    assert "No usable CUDA device" in caplog.text


def test_load_uses_pinned_revision_moves_model_to_eval_and_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Weight loading must honour the pinned Hub revision, put the model in
    eval mode on the target device, disable autograd, and only load once."""
    # Arrange
    import sys
    import types

    from biokit.esm import MODELS, REVISIONS

    tokenizer_calls: list[tuple[str, str]] = []
    model_calls: list[tuple[str, str]] = []
    grad_calls: list[bool] = []

    class _LoadedModel:
        def __init__(self) -> None:
            self.moved_to: str | None = None
            self.eval_called = False

        def to(self, device: str) -> _LoadedModel:
            self.moved_to = device
            return self

        def eval(self) -> _LoadedModel:
            self.eval_called = True
            return self

    loaded = _LoadedModel()
    fake_tok = _Tokenizer()

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name: str, *, revision: str) -> Any:
            tokenizer_calls.append((name, revision))
            return fake_tok

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(name: str, *, revision: str) -> Any:
            model_calls.append((name, revision))
            return loaded

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]  # test double
    fake_transformers.AutoModelForMaskedLM = _FakeAutoModel  # type: ignore[attr-defined]  # test double
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(torch, "set_grad_enabled", lambda flag: grad_calls.append(flag))
    monkeypatch.delenv("BIOKIT_ESM_REVISION", raising=False)

    client = EsmScorer("esm2-tiny", device="cpu")

    # Act
    client.load()
    client.load()  # second call must be a no-op

    # Assert
    expected_name = MODELS["esm2-tiny"]
    expected_rev = REVISIONS[expected_name]
    assert tokenizer_calls == [(expected_name, expected_rev)]
    assert model_calls == [(expected_name, expected_rev)]
    assert loaded.moved_to == "cpu"
    assert loaded.eval_called is True
    assert grad_calls == [False]
    assert client._tokenizer is fake_tok
    assert client._model is loaded


def test_load_respects_biokit_esm_revision_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BIOKIT_ESM_REVISION overrides the pinned revision for custom checkpoints."""
    # Arrange
    import sys
    import types

    seen_revisions: list[str] = []

    class _StubModel:
        def to(self, _device: str) -> _StubModel:
            return self

        def eval(self) -> _StubModel:
            return self

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = type(  # type: ignore[attr-defined]  # test double
        "T",
        (),
        {
            "from_pretrained": staticmethod(
                lambda _n, *, revision: seen_revisions.append(revision) or _Tokenizer()
            )
        },
    )
    fake_transformers.AutoModelForMaskedLM = type(  # type: ignore[attr-defined]  # test double
        "M", (), {"from_pretrained": staticmethod(lambda _n, *, revision: _StubModel())}
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(torch, "set_grad_enabled", lambda _flag: None)
    monkeypatch.setenv("BIOKIT_ESM_REVISION", "custom-sha-123456")

    client = EsmScorer("org/custom-esm", device="cpu")

    # Act
    client.load()

    # Assert
    assert seen_revisions == ["custom-sha-123456"]


def test_saturation_scan_skips_non_standard_residues_with_a_warning(
    scorer: EsmScorer, caplog: pytest.LogCaptureFixture
) -> None:
    """An ambiguous residue like X has no wild-type column; it must be skipped
    with a warning while standard positions are still scored."""
    # Arrange
    seq_with_x = "MXKVE"

    # Act
    with caplog.at_level("WARNING", logger="biokit.esm"):
        variants = scorer.saturation_scan(seq_with_x, [1, 2, 3])

    # Assert: positions 1 (M) and 3 (K) produce 19 variants each; position 2 (X) is skipped.
    assert len(variants) == 2 * 19
    assert {v.position for v in variants} == {1, 3}
    assert "skipping non-standard residue X at 2" in caplog.text


# -- the real thing -----------------------------------------------------


@pytest.mark.integration
def test_a_real_checkpoint_ranks_a_disruptive_substitution_below_a_conservative_one() -> None:
    # Arrange: a tiny public ESM-2. Proline in a helix is the textbook breaker;
    # isoleucine-to-valine is the textbook tolerated swap.
    real = EsmScorer("esm2-tiny", device="cpu", batch_size=4)

    # Act
    scored = {v.name: v.score for v in real.score_variants(SEQUENCE, ["I10P", "I10V"])}

    # Assert
    assert scored["I10P"] < scored["I10V"]
