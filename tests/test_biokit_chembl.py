"""Tests for biokit's ChEMBL access.

Offline: every HTTP call is stubbed. The point is the query contract, not EBI.
"""

from __future__ import annotations

from typing import Any

import pytest

from biokit._http import HttpError
from biokit.data.chembl import (
    Chembl,
    canonical_smiles,
    is_chembl_id,
    normalise_activity_types,
)


@pytest.fixture
def chembl(monkeypatch: pytest.MonkeyPatch) -> Chembl:
    """A client whose transport is replaced by a recorder."""
    client = Chembl()
    client.calls = []  # type: ignore[attr-defined]
    client.responses = {}  # type: ignore[attr-defined]

    def fake_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        client.calls.append((path, dict(params or {})))  # type: ignore[attr-defined]
        return client.responses.get(path, {})  # type: ignore[attr-defined]

    monkeypatch.setattr(client, "_get", fake_get)
    return client


def _activity_page(records: list[dict[str, Any]], *, total: int, has_next: bool) -> dict[str, Any]:
    return {
        "activities": records,
        "page_meta": {"total_count": total, "next": "/next" if has_next else None},
    }


# -- the guard that matters ---------------------------------------------


def test_searching_activities_without_a_target_is_refused(chembl: Chembl) -> None:
    # The omission behind 1,925 requests and a 10.5M-token prompt.
    with pytest.raises(ValueError, match="requires target_chembl_id"):
        chembl.search_activities("")


def test_the_refusal_tells_the_caller_what_to_do_instead(chembl: Chembl) -> None:
    with pytest.raises(ValueError, match="resolve_target"):
        chembl.search_activities("   ")


def test_a_malformed_target_id_is_refused_before_any_request(chembl: Chembl) -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="not a ChEMBL id"):
        chembl.search_activities("AKT1")
    assert chembl.calls == [], "nothing should be fetched for an invalid id"  # type: ignore[attr-defined]


def test_activity_search_is_capped_and_reports_truncation(chembl: Chembl) -> None:
    # Arrange: a target with far more activities than the cap.
    rows = [{"molecule_chembl_id": f"CHEMBL{i}", "standard_value": i} for i in range(1000)]
    chembl.responses["activity.json"] = _activity_page(  # type: ignore[attr-defined]
        rows, total=250_000, has_next=True
    )

    # Act
    page = chembl.search_activities("CHEMBL4282", max_records=200, max_pages=5)

    # Assert
    assert len(page) == 200
    assert page.truncated is True
    assert page.total == 250_000
    assert "Narrow the query" in page.summary()


# -- query correctness --------------------------------------------------


def test_bounded_potency_uses_the_double_underscore_filter(chembl: Chembl) -> None:
    # ChEMBL ignores unknown params, so the single-underscore spelling silently
    # returned every potency.
    chembl.responses["activity.json"] = _activity_page([], total=0, has_next=False)  # type: ignore[attr-defined]

    # Act
    chembl.search_activities("CHEMBL4282", max_value_nM=100)

    # Assert
    _, params = chembl.calls[0]  # type: ignore[attr-defined]
    assert params["standard_value__lte"] == 100.0


def test_only_exact_and_upper_bounded_relations_are_requested(chembl: Chembl) -> None:
    # A ">" potency says nothing about how active a compound is.
    chembl.responses["activity.json"] = _activity_page([], total=0, has_next=False)  # type: ignore[attr-defined]

    # Act
    chembl.search_activities("CHEMBL4282")

    # Assert
    _, params = chembl.calls[0]  # type: ignore[attr-defined]
    assert params["standard_relation__in"] == "=,<,<="


def test_activity_types_are_normalised_to_chembl_spelling(chembl: Chembl) -> None:
    chembl.responses["activity.json"] = _activity_page([], total=0, has_next=False)  # type: ignore[attr-defined]

    # Act
    chembl.search_activities("CHEMBL4282", activity_types="ki,KD,ic50")

    # Assert — case-sensitive matching means KI/KD would hit almost nothing.
    _, params = chembl.calls[0]  # type: ignore[attr-defined]
    assert params["standard_type__in"] == "Ki,Kd,IC50"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("ic50", ["IC50"]),
        ("KI", ["Ki"]),
        (["kd", "Kd"], ["Kd"]),
        ("", []),
        ("IC50, Ki ", ["IC50", "Ki"]),
        ("NovelType", ["NovelType"]),
    ],
)
def test_normalise_activity_types(given: Any, expected: list[str]) -> None:
    assert normalise_activity_types(given) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("CHEMBL25", True),
        ("chembl25", True),
        (" CHEMBL4282 ", True),
        ("AKT1", False),
        ("CHEMBL", False),
        ("", False),
    ],
)
def test_is_chembl_id(value: str, expected: bool) -> None:
    assert is_chembl_id(value) is expected


# -- target resolution --------------------------------------------------


def test_resolve_target_prefers_a_single_protein_in_the_right_organism(
    chembl: Chembl,
) -> None:
    # Arrange — a benchmark run was handed a rat natriuretic-peptide target for
    # a human query and spent ~324s discovering it. All three hits below carry
    # the queried name, so organism and target type are what decide.
    chembl.responses["target/search.json"] = {  # type: ignore[attr-defined]
        "targets": [
            {
                "target_chembl_id": "CHEMBL1",
                "target_type": "ORGANISM",
                "organism": "Homo sapiens",
                "pref_name": "AKT1",
            },
            {
                "target_chembl_id": "CHEMBL2",
                "target_type": "SINGLE PROTEIN",
                "organism": "Rattus norvegicus",
                "pref_name": "AKT1",
            },
            {
                "target_chembl_id": "CHEMBL4282",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "pref_name": "AKT1",
            },
        ]
    }

    # Act
    target = chembl.resolve_target(target_name="AKT1")

    # Assert
    assert target["target_chembl_id"] == "CHEMBL4282"


def test_resolve_target_without_an_id_or_name_is_refused(chembl: Chembl) -> None:
    with pytest.raises(ValueError, match="target_chembl_id"):
        chembl.resolve_target()


def test_resolve_target_reports_when_nothing_matches(chembl: Chembl) -> None:
    chembl.responses["target/search.json"] = {"targets": []}  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="no target matching"):
        chembl.resolve_target(target_name="nonsense")


def test_get_target_returns_none_for_a_missing_target(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    def raise_404(path: str, params: Any = None) -> dict[str, Any]:
        raise HttpError("404", status=404)

    monkeypatch.setattr(chembl, "_get", raise_404)

    # Act / Assert
    assert chembl.get_target("CHEMBL999999") is None


def test_get_target_propagates_errors_other_than_404(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_500(path: str, params: Any = None) -> dict[str, Any]:
        raise HttpError("500", status=500, transient=True)

    monkeypatch.setattr(chembl, "_get", raise_500)

    with pytest.raises(HttpError):
        chembl.get_target("CHEMBL25")


# -- the task-2 shape ---------------------------------------------------


def test_active_inhibitors_ranks_by_potency_and_attaches_smiles(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: the same molecule measured twice keeps its best potency.
    chembl.responses["activity.json"] = _activity_page(  # type: ignore[attr-defined]
        [
            {"molecule_chembl_id": "CHEMBL_B", "standard_value": 50.0, "standard_type": "IC50"},
            {"molecule_chembl_id": "CHEMBL_A", "standard_value": 5.0, "standard_type": "Ki"},
            {"molecule_chembl_id": "CHEMBL_A", "standard_value": 900.0, "standard_type": "IC50"},
        ],
        total=3,
        has_next=False,
    )
    monkeypatch.setattr(
        chembl,
        "get_molecules",
        lambda ids: {
            mol_id: {"molecule_structures": {"canonical_smiles": f"C-{mol_id}"}} for mol_id in ids
        },
    )

    # Act
    actives = chembl.active_inhibitors("CHEMBL4282", limit=5)

    # Assert
    assert [a["molecule_chembl_id"] for a in actives] == ["CHEMBL_A", "CHEMBL_B"]
    assert actives[0]["standard_value_nM"] == 5.0, "best measurement wins per molecule"
    assert actives[0]["smiles"] == "C-CHEMBL_A"


def test_active_inhibitors_drops_molecules_without_structures(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A molecule with no SMILES cannot be docked, so it must not reach the caller.
    chembl.responses["activity.json"] = _activity_page(  # type: ignore[attr-defined]
        [{"molecule_chembl_id": "CHEMBL_X", "standard_value": 1.0}], total=1, has_next=False
    )
    monkeypatch.setattr(chembl, "get_molecules", lambda ids: {"CHEMBL_X": {}})

    # Act
    assert chembl.active_inhibitors("CHEMBL4282") == []


def test_active_inhibitors_ignores_unparseable_potencies(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    chembl.responses["activity.json"] = _activity_page(  # type: ignore[attr-defined]
        [
            {"molecule_chembl_id": "CHEMBL_A", "standard_value": "n/a"},
            {"molecule_chembl_id": "CHEMBL_B", "standard_value": 7.0},
        ],
        total=2,
        has_next=False,
    )
    monkeypatch.setattr(
        chembl,
        "get_molecules",
        lambda ids: {i: {"molecule_structures": {"canonical_smiles": "C"}} for i in ids},
    )

    # Act
    actives = chembl.active_inhibitors("CHEMBL4282")

    # Assert
    assert [a["molecule_chembl_id"] for a in actives] == ["CHEMBL_B"]


def test_canonical_smiles_handles_a_record_without_structures() -> None:
    assert canonical_smiles({}) is None
    assert canonical_smiles({"molecule_structures": {}}) is None
    assert canonical_smiles({"molecule_structures": {"canonical_smiles": "CCO"}}) == "CCO"


# -- target ranking (ChEMBL's own order is not relevance-ranked) ---------

_AKT1_HITS = [
    {
        "target_chembl_id": "CHEMBL4523748",
        "target_type": "PROTEIN-PROTEIN INTERACTION",
        "organism": "Homo sapiens",
        "pref_name": "AKT1/PPP1CA",
        "target_components": [],
    },
    {
        "target_chembl_id": "CHEMBL5859",
        "target_type": "SINGLE PROTEIN",
        "organism": "Mus musculus",
        "pref_name": "RAC-alpha serine/threonine-protein kinase",
        "target_components": [
            {
                "target_component_synonyms": [
                    {"component_synonym": "Akt1"},
                    {"component_synonym": "AKT1 kinase"},
                ]
            }
        ],
    },
    {
        "target_chembl_id": "CHEMBL1255161",
        "target_type": "SINGLE PROTEIN",
        "organism": "Homo sapiens",
        "pref_name": "Proline-rich AKT1 substrate 1",
        "target_components": [
            {
                "target_component_synonyms": [
                    {"component_synonym": "AKT1S1"},
                    {"component_synonym": "PRAS40"},
                ]
            }
        ],
    },
    {
        "target_chembl_id": "CHEMBL4282",
        "target_type": "SINGLE PROTEIN",
        "organism": "Homo sapiens",
        "pref_name": "RAC-alpha serine/threonine-protein kinase",
        "target_components": [
            {
                "target_component_synonyms": [
                    {"component_synonym": "AKT1"},
                    {"component_synonym": "PKB"},
                ]
            }
        ],
    },
]


def test_resolve_target_picks_the_exact_synonym_match_not_the_first_hit(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: the real ChEMBL ordering, in which AKT1 itself comes last.
    monkeypatch.setattr(chembl, "search_targets", lambda q, **kw: list(_AKT1_HITS))

    # Act
    target = chembl.resolve_target(target_name="AKT1")

    # Assert
    assert target["target_chembl_id"] == "CHEMBL4282"


def test_an_exact_synonym_outranks_a_substring_match(chembl: Chembl) -> None:
    # 'Proline-rich AKT1 substrate 1' merely contains the query.
    exact = Chembl.score_target(_AKT1_HITS[3], "AKT1", "Homo sapiens")
    substring = Chembl.score_target(_AKT1_HITS[2], "AKT1", "Homo sapiens")
    assert exact > substring


def test_organism_breaks_a_tie_between_exact_matches(chembl: Chembl) -> None:
    # Mouse Akt1 matches the name exactly too; the organism decides.
    human = Chembl.score_target(_AKT1_HITS[3], "AKT1", "Homo sapiens")
    mouse = Chembl.score_target(_AKT1_HITS[1], "AKT1", "Homo sapiens")
    assert human > mouse


def test_resolve_target_refuses_when_no_name_matches(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: hits that share no name with the query at all.
    monkeypatch.setattr(
        chembl,
        "search_targets",
        lambda q, **kw: [
            {
                "target_chembl_id": "CHEMBL1",
                "pref_name": "Something else",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
            }
        ],
    )

    # Act / Assert — silently returning a wrong protein is the failure to avoid.
    with pytest.raises(ValueError, match="No ChEMBL target name matches"):
        chembl.resolve_target(target_name="AKT1")


def test_the_refusal_lists_the_closest_hits(
    chembl: Chembl, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        chembl,
        "search_targets",
        lambda q, **kw: [
            {
                "target_chembl_id": "CHEMBL999",
                "pref_name": "Other",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
            }
        ],
    )
    with pytest.raises(ValueError, match="CHEMBL999"):
        chembl.resolve_target(target_name="AKT1")
