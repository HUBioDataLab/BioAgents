"""Tests for homology without a queue.

Benchmark task 3 asked which monkeypox protein is most conserved across
orthopoxviruses, and twice spent its whole hour in an NCBI BLAST queue --
once for 2,580s under v1, once for 3,216s under v2 -- returning nothing
either time. OpenCode won it by going somewhere else entirely.

The queue is the wrong tool for that question. "How conserved is this
protein across these organisms" names its own subjects: a few dozen
sequences, not all of nr. Aligning them directly is seconds of work, needs
no third party, and answers exactly what was asked.
"""

from __future__ import annotations

import pytest

from biokit.homology import Alignment, conservation, identity, search

# Two real, closely related sequence fragments and one unrelated one.
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
UBIQUITIN_VARIANT = "MQIFVKTLTGKTITLEVESSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
UNRELATED = "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSEFAAAAAAWWWWWWCCCCCCDDDDDDEEEEEEFFFFFFGGGG"


class TestIdentity:
    def test_a_sequence_is_identical_to_itself(self) -> None:
        assert identity(UBIQUITIN, UBIQUITIN) == pytest.approx(100.0)

    def test_one_substitution_in_seventy_six_residues(self) -> None:
        """75 of 76 positions match."""
        assert identity(UBIQUITIN, UBIQUITIN_VARIANT) == pytest.approx(98.7, abs=0.2)

    def test_unrelated_sequences_align_only_over_a_short_window(self) -> None:
        """A local aligner always finds *something*; coverage is the tell.

        These two share a 7-residue coincidence at 43% identity. Read as a
        number on its own that is homology, which is why nothing in this
        module ranks on identity without coverage beside it.
        """
        from biokit.homology import align

        hit = align(UBIQUITIN, UNRELATED)

        assert hit.coverage < 20.0

    def test_an_empty_sequence_is_an_error_not_a_zero(self) -> None:
        """Silently scoring 0% would read as "found nothing", not "bad input"."""
        with pytest.raises(ValueError, match="empty"):
            identity("", UBIQUITIN)


class TestSearch:
    def test_subjects_come_back_ranked_by_identity(self) -> None:
        hits = search(
            UBIQUITIN,
            {"self": UBIQUITIN, "variant": UBIQUITIN_VARIANT, "other": UNRELATED},
        )

        assert [h.subject for h in hits] == ["self", "variant", "other"]
        assert hits[0].identity > hits[1].identity > hits[2].identity

    def test_a_threshold_drops_the_noise(self) -> None:
        hits = search(
            UBIQUITIN, {"variant": UBIQUITIN_VARIANT, "other": UNRELATED}, min_identity=90.0
        )

        assert [h.subject for h in hits] == ["variant"]

    def test_every_hit_reports_coverage(self) -> None:
        """Identity over a tenth of the protein is not homology."""
        (hit,) = search(UBIQUITIN, {"fragment": UBIQUITIN[:20]})

        assert hit.coverage < 30.0
        assert isinstance(hit, Alignment)

    def test_searching_nothing_finds_nothing(self) -> None:
        assert search(UBIQUITIN, {}) == []


class TestConservation:
    def test_a_protein_present_everywhere_scores_above_a_patchy_one(self) -> None:
        """The actual question task 3 asks, reduced to its arithmetic."""
        proteomes = {
            "virus_a": {"vp1": UBIQUITIN, "vp2": UNRELATED},
            "virus_b": {"vp1": UBIQUITIN_VARIANT, "vp2": UNRELATED},
            "virus_c": {"vp1": UBIQUITIN},
        }

        scored = conservation({"vp1": UBIQUITIN, "vp2": UNRELATED}, proteomes)

        assert scored["vp1"].organisms_found == 3
        assert scored["vp2"].organisms_found == 2
        # vp2 is identical in both organisms that carry it, so it wins on
        # mean identity alone -- and is still the less conserved protein.
        # Ranking on identity without presence says the opposite, which is
        # the mistake `score` exists to prevent.
        assert scored["vp2"].mean_identity > scored["vp1"].mean_identity
        assert scored["vp1"].score > scored["vp2"].score

    def test_an_organism_missing_the_protein_lowers_its_score(self) -> None:
        everywhere = conservation({"p": UBIQUITIN}, {"a": {"p": UBIQUITIN}, "b": {"p": UBIQUITIN}})
        patchy = conservation({"p": UBIQUITIN}, {"a": {"p": UBIQUITIN}, "b": {"q": UNRELATED}})

        assert everywhere["p"].score > patchy["p"].score

    def test_the_result_names_where_each_number_came_from(self) -> None:
        """A conservation score with no provenance cannot be checked."""
        scored = conservation({"p": UBIQUITIN}, {"a": {"p": UBIQUITIN_VARIANT}})

        assert scored["p"].per_organism["a"].subject == "p"
        assert scored["p"].per_organism["a"].identity > 90.0
