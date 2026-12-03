"""Tests for biokit's cheminformatics layer.

The scaffold-split tests are the ones that matter. A split that leaks analogues
across the train/test boundary reports a better AUROC for worse science, and
nothing downstream can detect it.
"""

from __future__ import annotations

import numpy as np
import pytest

from biokit import chem

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
BENZENE = "c1ccccc1"
TOLUENE = "Cc1ccccc1"
ETHANOL = "CCO"

_DATASET = [
    ASPIRIN,
    "CC(=O)Oc1ccccc1C(=O)OC",
    "CC(=O)Oc1ccccc1C(=O)N",
    BENZENE,
    TOLUENE,
    "CCc1ccccc1",
    "c1ccc2ccccc2c1",
    "c1ccc2ccccc2c1C",
    "c1ccncc1",
    ETHANOL,
]


# -- parsing ------------------------------------------------------------


def test_an_unparsable_smiles_names_itself_in_the_error() -> None:
    # The old tool returned None and failed later with an AttributeError.
    with pytest.raises(chem.InvalidSmilesError, match="not-a-molecule"):
        chem.mol("not-a-molecule")


def test_parse_many_reports_which_rows_failed_rather_than_dropping_them() -> None:
    # Arrange: silently shortening the list misaligns it with the labels.
    # Act
    molecules, failed = chem.parse_many([ETHANOL, "???", BENZENE])

    # Assert
    assert len(molecules) == 2
    assert failed == [1]


def test_canonical_collapses_equivalent_spellings() -> None:
    assert chem.canonical("OCC") == chem.canonical("CCO")


# -- descriptors --------------------------------------------------------


def test_properties_match_known_values_for_aspirin() -> None:
    # Act
    props = chem.properties(ASPIRIN)

    # Assert
    assert props.molecular_weight == pytest.approx(180.16, abs=0.01)
    assert props.heavy_atoms == 13
    assert props.rings == 1
    assert 0.0 <= props.qed <= 1.0


def test_aspirin_violates_no_lipinski_rules() -> None:
    assert chem.properties(ASPIRIN).lipinski_violations == 0


def test_a_heavy_greasy_molecule_violates_several_rules() -> None:
    # Arrange: a long alkane chain — high logP, high mass.
    props = chem.properties("C" * 45)

    # Act / Assert
    assert props.lipinski_violations >= 2


def test_properties_flatten_to_a_dataframe_row() -> None:
    row = chem.properties(ETHANOL).as_dict()
    assert row["smiles"] == "CCO"
    assert "lipinski_violations" in row


# -- fingerprints -------------------------------------------------------


def test_a_fingerprint_is_a_dense_binary_vector() -> None:
    # Act
    fp = chem.fingerprint(ASPIRIN)

    # Assert
    assert fp.shape == (chem.DEFAULT_N_BITS,)
    assert set(np.unique(fp).tolist()) <= {0, 1}
    assert fp.sum() > 0


def test_fingerprint_width_is_configurable() -> None:
    assert chem.fingerprint(ASPIRIN, n_bits=512).shape == (512,)


def test_the_matrix_reports_which_input_rows_it_kept() -> None:
    # Arrange: alignment with the label vector depends on this.
    matrix, kept = chem.fingerprint_matrix([ETHANOL, "bogus", BENZENE])

    # Assert
    assert matrix.shape == (2, chem.DEFAULT_N_BITS)
    assert kept == [0, 2]


def test_an_entirely_unparsable_dataset_yields_an_empty_matrix() -> None:
    matrix, kept = chem.fingerprint_matrix(["???", "!!!"])
    assert matrix.shape == (0, chem.DEFAULT_N_BITS)
    assert kept == []


def test_a_molecule_is_identical_to_itself() -> None:
    assert chem.tanimoto(ASPIRIN, ASPIRIN) == pytest.approx(1.0)


def test_similar_molecules_score_above_dissimilar_ones() -> None:
    assert chem.tanimoto(BENZENE, TOLUENE) > chem.tanimoto(BENZENE, ETHANOL)


# -- scaffolds ----------------------------------------------------------


def test_the_scaffold_of_aspirin_is_its_ring_system() -> None:
    assert chem.scaffold(ASPIRIN) == "c1ccccc1"


def test_an_acyclic_molecule_has_an_empty_scaffold() -> None:
    # Empty is a real group, not a failure — it must stay its own bucket.
    assert chem.scaffold(ETHANOL) == ""


def test_molecules_sharing_a_ring_system_share_a_group() -> None:
    # Act
    groups = chem.scaffold_groups([BENZENE, TOLUENE, ETHANOL])

    # Assert
    assert groups["c1ccccc1"] == [0, 1]
    assert groups[""] == [2]


def test_unparsable_rows_are_not_grouped() -> None:
    assert sum(len(v) for v in chem.scaffold_groups([BENZENE, "???"]).values()) == 1


# -- the split ----------------------------------------------------------


def test_no_scaffold_appears_on_two_sides_of_the_split() -> None:
    # This is the whole point: analogue leakage inflates every metric.
    split = chem.scaffold_split(_DATASET, train_fraction=0.6, validation_fraction=0.2)
    groups = chem.scaffold_groups(_DATASET)

    sides = {
        "train": set(split.train),
        "validation": set(split.validation),
        "test": set(split.test),
    }
    for members in groups.values():
        hit = [name for name, side in sides.items() if side & set(members)]
        assert len(hit) == 1, f"scaffold group {members} leaked across {hit}"


def test_every_molecule_lands_in_exactly_one_side() -> None:
    split = chem.scaffold_split(_DATASET, train_fraction=0.6, validation_fraction=0.2)
    everything = list(split.train) + list(split.validation) + list(split.test)
    assert sorted(everything) == list(range(len(_DATASET)))
    assert len(everything) == len(set(everything))


def test_the_split_is_deterministic_across_calls() -> None:
    # No seed exists on purpose: a metric that moves with a seed is noise.
    first = chem.scaffold_split(_DATASET)
    second = chem.scaffold_split(_DATASET)
    assert first == second


def test_training_gets_roughly_the_requested_share() -> None:
    split = chem.scaffold_split(_DATASET, train_fraction=0.6, validation_fraction=0.2)
    assert 0.4 <= len(split.train) / len(_DATASET) <= 0.8


def test_validation_can_be_skipped_for_a_plain_train_test_split() -> None:
    split = chem.scaffold_split(_DATASET, train_fraction=0.8, validation_fraction=0.0)
    assert split.validation == ()
    assert split.test


def test_fractions_that_leave_no_test_set_are_refused() -> None:
    with pytest.raises(ValueError, match="leave room for a test set"):
        chem.scaffold_split(_DATASET, train_fraction=0.9, validation_fraction=0.2)


def test_a_negative_fraction_is_refused() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        chem.scaffold_split(_DATASET, train_fraction=0.0)


def test_an_empty_dataset_splits_into_nothing() -> None:
    assert chem.scaffold_split([]) == chem.Split((), (), ())


def test_the_split_repr_reports_sizes_not_index_dumps() -> None:
    # A 2,000-element index tuple in a transcript is pure token burn.
    text = repr(chem.scaffold_split(_DATASET))
    assert "train=" in text
    assert "0, 1, 2" not in text


# -- embedding ----------------------------------------------------------


def test_tsne_returns_two_dimensions_per_sample() -> None:
    # Act
    features = np.random.RandomState(0).rand(12, 32)

    # Assert
    assert chem.tsne(features).shape == (12, 2)


def test_tsne_works_on_a_handful_of_molecules() -> None:
    # The previous tool hardcoded perplexity=30 and died below 31 samples.
    features = np.random.RandomState(0).rand(5, 16)
    assert chem.tsne(features).shape == (5, 2)


def test_tsne_refuses_a_sample_too_small_to_embed() -> None:
    with pytest.raises(ValueError, match="at least 3 samples"):
        chem.tsne(np.zeros((2, 4)))


def test_tsne_refuses_a_non_matrix() -> None:
    with pytest.raises(ValueError, match="2-D feature matrix"):
        chem.tsne(np.zeros((4,)))


def test_tsne_is_reproducible_for_a_fixed_seed() -> None:
    features = np.random.RandomState(1).rand(10, 8)
    assert np.allclose(chem.tsne(features, seed=3), chem.tsne(features, seed=3))


# -- generation and selection -------------------------------------------


def test_brics_builds_molecules_that_are_not_the_seeds() -> None:
    # Act
    seeds = [ASPIRIN, "c1ccc(CN2CCOCC2)cc1"]
    generated = chem.brics_generate(seeds, count=5)

    # Assert
    assert generated
    assert not set(generated) & {chem.canonical(s) for s in seeds}


def test_generated_molecules_are_unique() -> None:
    generated = chem.brics_generate([ASPIRIN, "c1ccc(CN2CCOCC2)cc1"], count=8)
    assert len(generated) == len(set(generated))


def test_generation_is_reproducible_for_a_fixed_seed() -> None:
    seeds = [ASPIRIN, "c1ccc(CN2CCOCC2)cc1"]
    assert chem.brics_generate(seeds, count=5, seed=7) == chem.brics_generate(
        seeds, count=5, seed=7
    )


def test_generation_without_a_parsable_seed_is_refused() -> None:
    with pytest.raises(ValueError, match="parsable seed"):
        chem.brics_generate(["???"])


def test_a_diverse_subset_is_smaller_and_spread_out() -> None:
    # Act
    picked = chem.diverse_subset(_DATASET, count=4)

    # Assert
    assert len(picked) == 4
    assert picked == sorted(picked)


def test_asking_for_more_than_exists_returns_everything_parsable() -> None:
    assert chem.diverse_subset([ETHANOL, BENZENE], count=10) == [0, 1]


def test_a_diverse_subset_of_zero_is_refused() -> None:
    with pytest.raises(ValueError, match="count must be positive"):
        chem.diverse_subset(_DATASET, count=0)


def test_a_perfect_ranking_enriches_by_the_inverse_of_the_active_rate() -> None:
    # Arrange: 2 actives in 10, both ranked top.
    labels = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    scores = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]

    # Act / Assert — 100% hits in the top 20% against a 20% base rate.
    assert chem.enrichment_factor(labels, scores, fraction=0.2) == pytest.approx(5.0)


def test_a_ranking_with_no_actives_on_top_enriches_by_nothing() -> None:
    labels = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    scores = list(range(10, 0, -1))
    assert chem.enrichment_factor(labels, scores, fraction=0.2) == 0.0


def test_enrichment_needs_at_least_one_active() -> None:
    with pytest.raises(ValueError, match="at least one active"):
        chem.enrichment_factor([0, 0], [1.0, 2.0], fraction=0.5)


def test_an_out_of_range_fraction_is_refused() -> None:
    with pytest.raises(ValueError, match="fraction must be"):
        chem.enrichment_factor([1, 0], [1.0, 2.0], fraction=1.5)
