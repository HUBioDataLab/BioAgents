"""Tests for biokit's RCSB PDB access.

Offline. The parsing tests carry the weight: a "ligand" that is really a water
molecule, or a sequence read from SEQRES rather than the resolved residues,
produces a number that looks right and is not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from biokit._http import HttpError
from biokit.data.pdb import NON_LIGAND_RESIDUES, Ligand, Pdb

if TYPE_CHECKING:
    from pathlib import Path


def _hetatm(serial: int, atom: str, residue: str, number: int, x: float) -> str:
    """One HETATM record in real PDB column positions."""
    return (
        f"HETATM{serial:5d} {atom:<4} {residue:>3} A{number:4d}    "
        f"{x:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00 10.00"
    )


_STRUCTURE = "\n".join(
    [
        "ATOM      1  N   MET A   1      11.104  13.207  10.000  1.00 20.00           N",
        "ATOM      2  CA  MET A   1      12.104  13.207  10.000  1.00 20.00           C",
        "ATOM      3  CA  GLY A   2      13.104  13.207  10.000  1.00 20.00           C",
        "ATOM      4  CA  TRP B   1      14.104  13.207  10.000  1.00 20.00           C",
        _hetatm(10, "O", "HOH", 201, 20.0),
        _hetatm(11, "ZN", "ZN", 202, 21.0),
        *[_hetatm(20 + i, f"C{i}", "LIG", 301, 1.0 + i) for i in range(8)],
        *[_hetatm(40 + i, f"C{i}", "FRG", 302, 5.0 + i) for i in range(3)],
        "END",
    ]
)


class _Recorder:
    def __init__(self, text: str = "", payloads: dict[str, Any] | None = None) -> None:
        self.text = text
        self.payloads = payloads or {}
        self.calls: list[str] = []
        self.error: HttpError | None = None

    def get_text(self, url: str, params: Any = None, **_: Any) -> str:
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        return self.text

    def get_json(self, url: str, params: Any = None, **_: Any) -> Any:
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        for suffix, payload in self.payloads.items():
            if suffix in url:
                return payload
        return {}


@pytest.fixture
def pdb() -> Pdb:
    client = Pdb()
    client.http = _Recorder(text=_STRUCTURE)  # type: ignore[assignment]  # test double
    return client


# -- fetching -----------------------------------------------------------


def test_a_bad_identifier_is_refused_before_any_request(pdb: Pdb) -> None:
    # The old tool silently requested a URL built from a missing argument.
    with pytest.raises(ValueError, match="not a PDB id"):
        pdb.fetch("hemoglobin")
    assert pdb.http.calls == []  # type: ignore[attr-defined]  # test double


def test_an_identifier_is_case_insensitive(pdb: Pdb) -> None:
    pdb.fetch("4GV1")
    assert pdb.http.calls[0].endswith("/4gv1.pdb")  # type: ignore[attr-defined]  # test double


def test_an_unknown_format_is_refused(pdb: Pdb) -> None:
    with pytest.raises(ValueError, match="fmt must be"):
        pdb.fetch("4gv1", fmt="mmtf")


def test_a_missing_legacy_pdb_file_suggests_cif(pdb: Pdb) -> None:
    # Arrange: large structures exist only as mmCIF, and the raw 404 says so
    # nowhere an agent can act on.
    pdb.http.error = HttpError("not found", status=404)  # type: ignore[attr-defined]

    # Act / Assert
    with pytest.raises(HttpError, match="fmt='cif'"):
        pdb.fetch("6yyt")


def test_a_cif_404_is_not_rewritten(pdb: Pdb) -> None:
    pdb.http.error = HttpError("not found", status=404)  # type: ignore[attr-defined]  # test double
    with pytest.raises(HttpError, match="not found"):
        pdb.fetch("6yyt", fmt="cif")


def test_save_writes_the_structure_and_returns_the_path(pdb: Pdb, tmp_path: Path) -> None:
    # Act
    path = pdb.save("4gv1", tmp_path / "work")

    # Assert
    assert path.name == "4GV1.pdb"
    assert path.read_text(encoding="utf-8") == _STRUCTURE


# -- chains -------------------------------------------------------------


def test_chain_sequences_are_read_per_chain(pdb: Pdb) -> None:
    # Act
    chains = Pdb.chain_sequences(_STRUCTURE)

    # Assert
    assert chains == {"A": "MG", "B": "W"}


def test_duplicate_atoms_of_one_residue_count_once(pdb: Pdb) -> None:
    # Arrange: MET has two atom records above; the sequence must not say "MM".
    assert Pdb.chain_sequences(_STRUCTURE)["A"].count("M") == 1


def test_modified_selenomethionine_reads_as_methionine() -> None:
    line = "HETATM    1  CA  MSE A   1      11.1  13.2  10.0  1.00 20.00           C"
    assert Pdb.chain_sequences(line) == {"A": "M"}


def test_an_unparsable_residue_number_is_skipped() -> None:
    line = "ATOM      1  CA  ALA A   ??      11.1  13.2  10.0  1.00 20.00           C"
    assert Pdb.chain_sequences(line) == {}


# -- ligands ------------------------------------------------------------


def test_water_and_ions_are_not_ligands(pdb: Pdb) -> None:
    # Act
    names = {lig.residue_name for lig in Pdb.ligands(_STRUCTURE)}

    # Assert
    assert "HOH" not in names
    assert "ZN" not in names


def test_buffer_fragments_are_filtered_by_atom_count(pdb: Pdb) -> None:
    # Act — FRG has 3 atoms, below the drug-like default.
    assert {lig.residue_name for lig in Pdb.ligands(_STRUCTURE)} == {"LIG"}


def test_lowering_min_atoms_admits_the_fragment() -> None:
    names = {lig.residue_name for lig in Pdb.ligands(_STRUCTURE, min_atoms=2)}
    assert names == {"LIG", "FRG"}


def test_ligands_come_back_largest_first() -> None:
    ligands = Pdb.ligands(_STRUCTURE, min_atoms=1)
    counts = [lig.atom_count for lig in ligands]
    assert counts == sorted(counts, reverse=True)


def test_the_solvent_filter_covers_the_usual_suspects() -> None:
    for residue in ("HOH", "SO4", "GOL", "EDO", "DMS"):
        assert residue in NON_LIGAND_RESIDUES


def test_heavy_atom_count_excludes_hydrogens() -> None:
    # Arrange
    ligand = Ligand(
        residue_name="LIG",
        chain="A",
        residue_number=1,
        atom_count=3,
        atoms=(("C1", 0.0, 0.0, 0.0), ("H1", 1.0, 0.0, 0.0), ("O1", 2.0, 0.0, 0.0)),
    )

    # Act / Assert
    assert ligand.heavy_atom_count == 2


def test_a_ligand_renders_back_to_parsable_hetatm_records() -> None:
    # Arrange
    original = Pdb.ligands(_STRUCTURE)[0]

    # Act — round-trip it through the renderer.
    reparsed = Pdb.ligands(original.to_pdb_block(), min_atoms=1)[0]

    # Assert
    assert reparsed.residue_name == original.residue_name
    assert reparsed.atom_count == original.atom_count
    assert reparsed.atoms[0][1] == pytest.approx(original.atoms[0][1])


# -- metadata -----------------------------------------------------------


def test_entry_metadata_uppercases_the_identifier() -> None:
    client = Pdb()
    client.http = _Recorder(payloads={"entry": {"rcsb_id": "4GV1"}})  # type: ignore[assignment]  # test double
    client.entry_metadata("4gv1")
    assert client.http.calls[0].endswith("/entry/4GV1")  # type: ignore[attr-defined]  # test double


def test_stereochemistry_is_preferred_when_rcsb_offers_both() -> None:
    # A co-folding run that loses stereochemistry predicts the wrong enantiomer.
    client = Pdb()
    client.http = _Recorder(  # type: ignore[assignment]  # test double
        payloads={
            "chemcomp": {
                "rcsb_chem_comp_descriptor": {"SMILES": "CC(N)C", "SMILES_stereo": "C[C@H](N)C"}
            }
        }
    )
    assert client.ligand_smiles("ALA") == "C[C@H](N)C"


def test_plain_smiles_is_used_when_there_is_no_stereo_form() -> None:
    client = Pdb()
    client.http = _Recorder(  # type: ignore[assignment]  # test double
        payloads={"chemcomp": {"rcsb_chem_comp_descriptor": {"SMILES": "CCO"}}}
    )
    assert client.ligand_smiles("EOH") == "CCO"


def test_an_unknown_component_returns_none_rather_than_raising() -> None:
    client = Pdb()
    recorder = _Recorder()
    recorder.error = HttpError("missing", status=404)
    client.http = recorder  # type: ignore[assignment]  # test double
    assert client.ligand_smiles("ZZZ") is None


def test_a_server_error_on_a_component_still_propagates() -> None:
    client = Pdb()
    recorder = _Recorder()
    recorder.error = HttpError("boom", status=500, transient=True)
    client.http = recorder  # type: ignore[assignment]  # test double
    with pytest.raises(HttpError):
        client.ligand_smiles("LIG")


class TestStructureTextIsChecked:
    """Text with no coordinate records is not a structure with no chains.

    `chain_sequences` takes the contents of a PDB file, and it is easy to
    hand it the four-character id instead. It answered `{}` -- which reads
    as "this structure has no protein", not as "that was not a structure".
    An agent gets no traceback to fix, only a wrong fact, and spends its
    turns reasoning about it.
    """

    def test_an_id_passed_instead_of_the_file_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="fetch"):
            Pdb.chain_sequences("4gv1")

    def test_empty_text_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="no ATOM or HETATM records"):
            Pdb.chain_sequences("")

    def test_a_structure_of_only_ligands_is_not_an_error(self) -> None:
        """No protein chains is a real answer when there are real records."""
        only_het = "HETATM    1  C1  LIG A 501      11.1  22.2  33.3  1.00 20.0           C\n"

        assert Pdb.chain_sequences(only_het) == {}

    def test_a_real_structure_still_parses(self) -> None:
        atoms = (
            "ATOM      1  CA  MET A   1      11.1  22.2  33.3  1.00 20.0           C\n"
            "ATOM      2  CA  LYS A   2      12.1  22.2  33.3  1.00 20.0           C\n"
        )

        assert Pdb.chain_sequences(atoms) == {"A": "MK"}


def test_save_says_in_its_first_line_what_it_names_the_file() -> None:
    """The agent reads this line and nothing else about `save`.

    `save("4gv1", ...)` writes `4GV1.pdb`, because upper case is the PDB
    convention. An agent that asked for `4gv1` and was told only "writes it
    under *directory*" does not find the file it expected: the benchmark's
    first retrieval node spent a whole cell on `shutil.copyfile` putting the
    name back. One line in the summary the API reference carries is cheaper
    than a model call per run.
    """
    # Arrange
    summary = (Pdb.save.__doc__ or "").strip().split("\n")[0]

    # Assert
    assert "upper" in summary.lower()
    assert ".pdb" in summary or "<fmt>" in summary


# -- what a structure actually is ---------------------------------------


_ENTITY_PAYLOAD = {
    "rcsb_polymer_entity": {"pdbx_description": "RAC-alpha serine/threonine-protein kinase"},
    "rcsb_polymer_entity_container_identifiers": {
        "uniprot_ids": ["P31749"],
        "auth_asym_ids": ["A"],
    },
    "rcsb_entity_source_organism": [{"scientific_name": "Homo sapiens"}],
}


@pytest.fixture
def annotated() -> Pdb:
    client = Pdb()
    client.http = _Recorder(  # type: ignore[assignment]  # test double
        payloads={
            "core/entry/": {
                "rcsb_entry_container_identifiers": {"polymer_entity_ids": ["1"]},
                "struct": {"title": "PKB alpha in complex with AZD5363"},
            },
            "core/polymer_entity/": _ENTITY_PAYLOAD,
        }
    )
    return client


class TestPolymerEntities:
    """What protein a structure holds, from the depositor rather than a guess.

    Task 1's agent read 4GV1's chain A sequence, decided from the glycine-rich
    loop that it was "a CDK-family kinase, consistent with 4gv1 = CDK6", and
    carried that into the Boltz run name and the final report. It is AKT1:
    100% identity to P31749 over the fragment it eyeballed, 28% to CDK6. The
    entry is titled "PKB alpha in complex with AZD5363" and names P31749 in
    one call. Nothing was missing but the asking.
    """

    def test_it_names_the_protein(self, annotated: Pdb) -> None:
        entities = annotated.polymer_entities("4gv1")

        assert len(entities) == 1
        assert entities[0].name == "RAC-alpha serine/threonine-protein kinase"

    def test_it_carries_the_uniprot_accession(self, annotated: Pdb) -> None:
        assert annotated.polymer_entities("4gv1")[0].uniprot_ids == ("P31749",)

    def test_it_says_which_chains_the_entity_is(self, annotated: Pdb) -> None:
        assert annotated.polymer_entities("4gv1")[0].chains == ("A",)

    def test_it_carries_the_organism(self, annotated: Pdb) -> None:
        assert annotated.polymer_entities("4gv1")[0].organism == "Homo sapiens"

    def test_a_bad_identifier_is_refused_before_any_request(self, annotated: Pdb) -> None:
        with pytest.raises(ValueError, match="not a PDB id"):
            annotated.polymer_entities("hemoglobin")
        assert annotated.http.calls == []  # type: ignore[attr-defined]  # test double

    def test_an_entry_with_no_polymer_is_not_an_error(self) -> None:
        """A structure can be nucleic acid or ligand only; that is an answer."""
        client = Pdb()
        client.http = _Recorder(payloads={"core/entry/": {}})  # type: ignore[assignment]  # test double

        assert client.polymer_entities("1abc") == []

    def test_it_renders_as_one_readable_line(self, annotated: Pdb) -> None:
        """An agent puts this in its answer; it should not have to format it."""
        rendered = annotated.polymer_entities("4gv1")[0].render()

        assert "RAC-alpha serine/threonine-protein kinase" in rendered
        assert "P31749" in rendered
        assert "A" in rendered

    def test_minimal_entity_render_falls_back_to_entity_id(self) -> None:
        """An entity missing optional metadata renders cleanly without empty pipes."""
        from biokit.data.pdb import Entity

        # Act
        rendered = Entity(entity_id="2", name="").render()

        # Assert
        assert rendered == "entity 2"


def test_element_of_handles_empty_and_two_letter_element_names() -> None:
    """Older PDBs omit the element column; two-letter metals/halogens and blank
    names must still resolve to valid element symbols."""
    from biokit.data.pdb import element_of

    # Act / Assert
    assert element_of("   ") == "C"
    assert element_of("CL1") == "Cl"
    assert element_of("FE") == "Fe"
    assert element_of("1HB") == "H"


def test_ligands_skips_corrupt_hetatm_coordinates() -> None:
    """A malformed HETATM coordinate line must be ignored rather than aborting
    ligand extraction for the structure."""
    # Arrange
    pdb_text = (
        "HETATM    1  C1  LIG A 501       bad    22.200  33.300  1.00 20.00           C\n"
        "HETATM    2  C2  LIG A 501      11.100  22.200  33.300  1.00 20.00           C\n"
    )

    # Act
    found = Pdb.ligands(pdb_text, min_atoms=1)

    # Assert
    assert len(found) == 1
    assert found[0].atom_count == 1


def test_entry_metadata_rejects_non_object_response() -> None:
    """A non-dict payload from RCSB must raise TypeError immediately."""
    # Arrange
    client = Pdb()
    client.http = _Recorder(payloads={"core/entry/": ["not-a-dict"]})  # type: ignore[assignment]  # test double

    # Act / Assert
    with pytest.raises(TypeError, match="Unexpected RCSB response"):
        client.entry_metadata("4gv1")


def test_ligand_smiles_returns_none_when_descriptor_has_no_smiles() -> None:
    """When RCSB returns a chemcomp record without SMILES fields, return None."""
    # Arrange
    client = Pdb()
    client.http = _Recorder(  # type: ignore[assignment]  # test double
        payloads={"core/chemcomp/": {"rcsb_chem_comp_descriptor": {"InChI": "InChI=1S/..."}}}
    )

    # Act / Assert
    assert client.ligand_smiles("LIG") is None
