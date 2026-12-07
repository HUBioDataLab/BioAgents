"""Tests for biokit's structural comparison.

The symmetry test is the one that matters. The old tree contained no RMSD
implementation at all, so the benchmark agent wrote an index-wise one inline;
on a molecule with a symmetric ring that reports a large error for a perfectly
reproduced pose, and nothing downstream can tell that from a bad prediction.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from biokit import struct

if TYPE_CHECKING:
    from pathlib import Path

BENZOIC_ACID = "c1ccccc1C(=O)O"


def _embedded(smiles: str, *, seed: int = 1) -> Chem.Mol:
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(molecule, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(molecule)
    return molecule


def _ca_chain(
    count: int,
    *,
    chain: str = "A",
    first: int = 1,
    rotate: float = 0.0,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    lines = []
    for index in range(count):
        x = index * 3.8 * math.cos(rotate) + shift[0]
        y = index * 3.8 * math.sin(rotate) + shift[1]
        z = shift[2]
        number = first + index
        lines.append(
            f"ATOM  {index + 1:5d}  CA  ALA {chain}{number:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        )
    return "\n".join(lines)


# -- the symmetry contract ----------------------------------------------


def test_an_identical_pose_has_zero_rmsd() -> None:
    # Arrange
    molecule = _embedded(BENZOIC_ACID)

    # Act / Assert
    assert struct.pose_rmsd(molecule, Chem.Mol(molecule)).value == pytest.approx(0.0, abs=1e-6)


def test_a_renumbered_ring_is_still_the_same_pose() -> None:
    # Arrange: reverse the benzene ring's atom order. The coordinates are
    # untouched, so the true RMSD is zero.
    molecule = _embedded(BENZOIC_ACID)
    order = [0, 5, 4, 3, 2, 1, *range(6, molecule.GetNumAtoms())]
    renumbered = Chem.RenumberAtoms(molecule, order)

    # Act
    corrected = struct.pose_rmsd(molecule, renumbered).value
    naive = struct.naive_rmsd(molecule, renumbered).value

    # Assert — this gap is the entire reason the module exists.
    assert corrected == pytest.approx(0.0, abs=1e-6)
    assert naive > 1.0


def test_a_displaced_pose_reports_the_displacement() -> None:
    # Arrange: shift every atom by exactly 1 A along x.
    molecule = _embedded(BENZOIC_ACID)
    moved = Chem.Mol(molecule)
    conformer = moved.GetConformer()
    for index in range(moved.GetNumAtoms()):
        position = conformer.GetAtomPosition(index)
        conformer.SetAtomPosition(index, (position.x + 1.0, position.y, position.z))

    # Act / Assert
    assert struct.pose_rmsd(molecule, moved).value == pytest.approx(1.0, abs=1e-6)


def test_pose_rmsd_does_not_superpose_away_the_error() -> None:
    # A translated pose is a wrong pose; aligning first hides exactly that.
    molecule = _embedded(BENZOIC_ACID)
    moved = Chem.Mol(molecule)
    conformer = moved.GetConformer()
    for index in range(moved.GetNumAtoms()):
        position = conformer.GetAtomPosition(index)
        conformer.SetAtomPosition(index, (position.x + 5.0, position.y, position.z))

    assert struct.pose_rmsd(molecule, moved).value > 4.0
    assert struct.aligned_rmsd(molecule, Chem.Mol(moved)).value < 0.1


def test_the_result_says_whether_it_superposed() -> None:
    molecule = _embedded(BENZOIC_ACID)
    assert struct.pose_rmsd(molecule, Chem.Mol(molecule)).superposed is False
    assert struct.aligned_rmsd(molecule, Chem.Mol(molecule)).superposed is True


def test_the_result_renders_its_own_units_and_atom_count() -> None:
    text = str(struct.pose_rmsd(_embedded(BENZOIC_ACID), _embedded(BENZOIC_ACID)))
    assert " A over 9 atoms" in text
    assert "in place" in text


def test_rmsd_is_reported_over_heavy_atoms_only() -> None:
    # Benzoic acid: 9 heavy atoms, 15 with hydrogens.
    assert struct.pose_rmsd(_embedded(BENZOIC_ACID), _embedded(BENZOIC_ACID)).atom_count == 9


def test_comparing_different_molecules_is_refused() -> None:
    with pytest.raises(struct.StructureError, match="different heavy-atom counts"):
        struct.pose_rmsd(_embedded(BENZOIC_ACID), _embedded("CCO"))


def test_the_refusal_suggests_the_usual_cause() -> None:
    with pytest.raises(struct.StructureError, match="hydrogens"):
        struct.pose_rmsd(_embedded(BENZOIC_ACID), _embedded("CCO"))


def test_a_molecule_without_coordinates_is_refused() -> None:
    flat = Chem.MolFromSmiles(BENZOIC_ACID)
    with pytest.raises(struct.StructureError, match="3-D coordinates"):
        struct.pose_rmsd(flat, flat)


# -- reading ------------------------------------------------------------


def test_an_unreadable_block_names_the_format_it_tried() -> None:
    with pytest.raises(struct.StructureError, match="pdb"):
        struct.read_ligand("this is not a structure", fmt="pdb")


def test_bond_orders_come_from_the_template_smiles() -> None:
    # Arrange: a PDB round-trip loses bond orders entirely.
    molecule = _embedded(BENZOIC_ACID)
    flat = struct.read_ligand(Chem.MolToPDBBlock(molecule), fmt="pdb", sanitize=False)

    # Act
    restored = struct.assign_bond_orders(flat, BENZOIC_ACID)

    # Assert — aromaticity is only recoverable from the template.
    assert any(bond.GetIsAromatic() for bond in restored.GetBonds())


def test_a_template_that_does_not_match_is_refused() -> None:
    molecule = _embedded(BENZOIC_ACID)
    flat = struct.read_ligand(Chem.MolToPDBBlock(molecule), fmt="pdb", sanitize=False)
    with pytest.raises(struct.StructureError, match="does not match the template"):
        struct.assign_bond_orders(flat, "CCO")


def test_an_unparsable_template_is_refused() -> None:
    with pytest.raises(struct.StructureError, match="cannot parse the template"):
        struct.assign_bond_orders(_embedded(BENZOIC_ACID), "???")


# -- protein backbone ---------------------------------------------------


def test_a_backbone_reads_its_sequence_and_numbering() -> None:
    # Act
    trace = struct.backbone(_ca_chain(5))

    # Assert
    assert trace.sequence == "AAAAA"
    assert trace.residue_numbers == (1, 2, 3, 4, 5)
    assert trace.coordinates.shape == (5, 3)
    assert len(trace) == 5


def test_a_chain_can_be_chosen_explicitly() -> None:
    text = _ca_chain(3, chain="A") + "\n" + _ca_chain(7, chain="B")
    assert len(struct.backbone(text, chain="B")) == 7


def test_the_first_chain_is_the_default() -> None:
    text = _ca_chain(3, chain="A") + "\n" + _ca_chain(7, chain="B")
    assert struct.backbone(text).chain == "A"


def test_a_structure_with_no_backbone_is_refused() -> None:
    with pytest.raises(struct.StructureError, match="no C-alpha"):
        struct.backbone("HETATM    1  O   HOH A 201      1.0  2.0  3.0  1.00  0.00")


def test_a_missing_chain_names_itself_in_the_error() -> None:
    with pytest.raises(struct.StructureError, match="chain Z"):
        struct.backbone(_ca_chain(3), chain="Z")


# -- superposition ------------------------------------------------------


def test_a_rigidly_moved_structure_superposes_exactly() -> None:
    # Arrange: rotate and translate; a rigid motion must give RMSD 0.
    reference = _ca_chain(10)
    probe = _ca_chain(10, chain="B", first=101, rotate=0.3, shift=(10.0, -5.0, 2.0))

    # Act / Assert
    result = struct.protein_rmsd(reference, probe)
    # 1e-3 not 1e-6: PDB coordinates carry three decimal places.
    assert result.value == pytest.approx(0.0, abs=1e-3)
    assert result.atom_count == 10


def test_residues_are_matched_by_sequence_not_by_number() -> None:
    # Crystal structures renumber and start at arbitrary offsets; pairing by
    # residue number compares residue 1 with a different residue entirely.
    reference = _ca_chain(10, first=1)
    probe = _ca_chain(10, first=501)
    assert struct.protein_rmsd(reference, probe).value == pytest.approx(0.0, abs=1e-3)


def test_two_unrelated_chains_refuse_to_be_compared() -> None:
    reference = _ca_chain(10)
    probe = "\n".join(
        f"ATOM  {i:5d}  CA  TRP B{i:4d}    {i * 3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00"
        for i in range(1, 3)
    )
    with pytest.raises(struct.StructureError, match="same protein"):
        struct.protein_rmsd(reference, probe)


def test_kabsch_rejects_mismatched_arrays() -> None:
    with pytest.raises(struct.StructureError, match=r"\(N, 3\)"):
        struct.kabsch_rmsd(np.zeros((4, 3)), np.zeros((5, 3)))


def test_kabsch_rejects_an_empty_selection() -> None:
    with pytest.raises(struct.StructureError, match="zero atoms"):
        struct.kabsch_rmsd(np.zeros((0, 3)), np.zeros((0, 3)))


def test_superposition_does_not_fit_a_mirror_image() -> None:
    # Arrange: a reflected copy. An unguarded SVD fit would report ~0 and
    # declare a wrong-handed structure correct.
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mirrored = reference * np.array([1.0, 1.0, -1.0])

    # Act / Assert
    assert struct.kabsch_rmsd(reference, mirrored) > 0.1


# -- geometry -----------------------------------------------------------


def test_a_box_contains_the_ligand_it_was_derived_from() -> None:
    # Act
    molecule = _embedded(BENZOIC_ACID)
    centre, size = struct.bounding_box(molecule, padding=4.0)
    positions = struct.strip_hydrogens(molecule).GetConformer().GetPositions()

    # Assert
    assert np.all(np.abs(positions - centre) <= size / 2.0)


def test_padding_widens_the_box() -> None:
    molecule = _embedded(BENZOIC_ACID)
    tight = struct.bounding_box(molecule, padding=0.0)[1]
    loose = struct.bounding_box(molecule, padding=5.0)[1]
    assert np.all(loose > tight)


def test_a_centroid_sits_inside_its_own_bounding_box() -> None:
    molecule = _embedded(BENZOIC_ACID)
    centre, size = struct.bounding_box(molecule, padding=0.0)
    assert np.all(np.abs(struct.centroid(molecule) - centre) <= size / 2.0)


def test_contacts_are_ranked_nearest_first() -> None:
    # Act
    found = struct.contacts(_ca_chain(5), [(3.8, 0.5, 0.0)], cutoff=5.0)

    # Assert
    distances = [row["min_distance"] for row in found]
    assert distances == sorted(distances)


def test_contacts_report_the_residue_identity() -> None:
    found = struct.contacts(_ca_chain(5), [(0.0, 0.0, 0.0)], cutoff=2.0)
    assert found[0]["residue_name"] == "ALA"
    assert found[0]["one_letter"] == "A"
    assert found[0]["residue_number"] == 1


def test_a_distant_ligand_contacts_nothing() -> None:
    assert struct.contacts(_ca_chain(5), [(500.0, 500.0, 500.0)], cutoff=4.0) == []


def test_a_nonsense_cutoff_is_refused() -> None:
    with pytest.raises(struct.StructureError, match="cutoff must be positive"):
        struct.contacts(_ca_chain(5), [(0.0, 0.0, 0.0)], cutoff=0.0)


def test_malformed_ligand_coordinates_are_refused() -> None:
    with pytest.raises(struct.StructureError, match=r"\(N, 3\)"):
        struct.contacts(_ca_chain(5), [(0.0, 0.0)], cutoff=4.0)  # type: ignore[list-item]  # test double


# -- where two structures actually disagree -----------------------------


def _chain(letter: str, coords: list[tuple[float, float, float]], start: int = 1) -> str:
    """A C-alpha-only PDB block of alanines at *coords*."""
    return "\n".join(
        f"ATOM  {i + 1:5d}  CA  ALA {letter}{start + i:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        for i, (x, y, z) in enumerate(coords)
    )


class TestWhereTwoStructuresDisagree:
    """One RMSD cannot tell a bad model from a good one with a loose loop.

    Task 1's co-fold scored 4.540 A C-alpha RMSD against 4GV1, which reads
    as a poor prediction. Eleven residues -- 297-307, AKT1's activation
    loop, immediately before the Thr308 whose phosphorylation the crystal
    has and the prediction never saw -- carry all of it, one of them 30.2 A
    out. The other 318 superpose at 1.268 A and the binding pocket at
    0.542 A. The single number said none of that, and it is the first
    thing anyone asks after seeing it.
    """

    @staticmethod
    def _pair() -> tuple[str, str]:
        straight = [(float(i) * 3.8, 0.0, 0.0) for i in range(20)]
        bent = list(straight)
        for i in (8, 9, 10):  # a three-residue loop thrown well off
            bent[i] = (straight[i][0], 25.0, 0.0)
        return _chain("A", straight), _chain("A", bent)

    def test_it_finds_the_residues_that_disagree(self) -> None:
        reference, probe = self._pair()

        report = struct.disagreement(reference, probe, cutoff=5.0)

        assert [(s.start, s.end) for s in report.outliers] == [(9, 11)]

    def test_the_trimmed_rmsd_shows_what_the_rest_is_worth(self) -> None:
        reference, probe = self._pair()

        report = struct.disagreement(reference, probe, cutoff=5.0)

        assert report.rmsd > 4.0
        assert report.trimmed_rmsd < 0.5

    def test_a_span_carries_its_worst_residue(self) -> None:
        reference, probe = self._pair()

        span = struct.disagreement(reference, probe, cutoff=5.0).outliers[0]

        # Less than the 25 A the loop was moved: the optimal superposition
        # shifts to compromise between the two, which is exactly why the
        # distance has to be measured after it rather than before.
        assert span.residues == 3
        assert 15.0 < span.max_distance < 25.0

    def test_two_identical_structures_disagree_nowhere(self) -> None:
        reference, _ = self._pair()

        report = struct.disagreement(reference, reference, cutoff=5.0)

        assert report.outliers == ()
        assert report.rmsd == pytest.approx(0.0, abs=1e-6)
        assert report.trimmed_rmsd == pytest.approx(0.0, abs=1e-6)

    def test_separate_loops_are_separate_spans(self) -> None:
        # Two small loops on a long chain. Perturbing a large fraction of a
        # short one drags the whole superposition instead, and then the
        # outliers really are everywhere — a property of the measurement,
        # not of this function.
        straight = [(float(i) * 3.8, 0.0, 0.0) for i in range(40)]
        bent = list(straight)
        for i in (5, 6, 25, 26):
            bent[i] = (straight[i][0], 12.0, 0.0)
        report = struct.disagreement(_chain("A", straight), _chain("A", bent), cutoff=5.0)

        assert [(s.start, s.end) for s in report.outliers] == [(6, 7), (26, 27)]
        assert report.trimmed_rmsd < 0.01

    def test_it_reads_as_one_line(self) -> None:
        reference, probe = self._pair()

        rendered = struct.disagreement(reference, probe, cutoff=5.0).render()

        assert "9-11" in rendered
        assert "A" in rendered

    def test_the_rmsd_matches_protein_rmsd(self) -> None:
        """Same measurement, so the two must never disagree."""
        reference, probe = self._pair()

        report = struct.disagreement(reference, probe, cutoff=5.0)

        assert report.rmsd == pytest.approx(struct.protein_rmsd(reference, probe).value)


# -- two frames pretending to be one ------------------------------------


class TestPoseRmsdRefusesACrossFrameComparison:
    """`pose_rmsd` assumed a shared coordinate frame and never checked it.

    Task 1 asks for the RMSD between a crystal complex and a co-folded
    prediction. Boltz writes its own frame; the crystal is in the PDB's.
    On one run the two proteins' centroids were 32.5 A apart, the ligands
    24 A apart, and `pose_rmsd` dutifully returned 23.998 A. The agent
    reported it as a finding -- "the co-folded ligand pose does not
    reproduce the crystal" -- the verifier node passed it, and the
    benchmark scored the case complete with every deliverable present.
    The number was an artefact of comparing two frames.

    The prompt already warned that this function does not superpose. A
    warning that is read once and a function that returns a confident
    wrong number are not an even match, so the function refuses instead.

    A wrong pose and a wrong frame differ in scale: a pose misplaced
    within its pocket moves by about the size of the ligand, a frame
    apart moves by the size of the gap between two origins. The threshold
    is deliberately generous, and there is an escape hatch for a pose that
    really is that bad.
    """

    @staticmethod
    def _shifted(molecule: Chem.Mol, distance: float) -> Chem.Mol:
        moved = Chem.Mol(molecule)
        conformer = moved.GetConformer()
        for index in range(moved.GetNumAtoms()):
            p = conformer.GetAtomPosition(index)
            conformer.SetAtomPosition(index, (p.x + distance, p.y, p.z))
        return moved

    def test_a_distant_copy_is_refused(self) -> None:
        molecule = _embedded(BENZOIC_ACID)

        with pytest.raises(struct.StructureError, match="coordinate frame"):
            struct.pose_rmsd(molecule, self._shifted(molecule, 40.0))

    def test_the_message_says_what_to_do_instead(self) -> None:
        molecule = _embedded(BENZOIC_ACID)

        with pytest.raises(struct.StructureError) as caught:
            struct.pose_rmsd(molecule, self._shifted(molecule, 40.0))

        message = str(caught.value)
        assert "superpose" in message.lower()
        assert "allow_distant" in message

    def test_a_merely_wrong_pose_still_measures(self) -> None:
        # The displacement this metric exists to report must survive.
        molecule = _embedded(BENZOIC_ACID)

        assert struct.pose_rmsd(molecule, self._shifted(molecule, 5.0)).value > 4.0

    def test_the_escape_hatch_returns_the_number(self) -> None:
        # Sometimes a pose really is that far out, and the caller knows.
        molecule = _embedded(BENZOIC_ACID)

        result = struct.pose_rmsd(molecule, self._shifted(molecule, 40.0), allow_distant=True)

        assert result.value == pytest.approx(40.0, abs=1e-6)

    def test_an_identical_pose_is_never_refused(self) -> None:
        molecule = _embedded(BENZOIC_ACID)

        assert struct.pose_rmsd(molecule, Chem.Mol(molecule)).value == pytest.approx(0.0, abs=1e-6)


# -- reading formats, PDBQT round-trip, and parsing edge cases ----------


def test_read_ligand_reads_from_path_sdf_mol_and_mol2(tmp_path: Path) -> None:
    """read_ligand must infer formats from file paths and handle sdf, mol, and mol2."""
    # Arrange
    mol = _embedded("CCO")
    mol_block = Chem.MolToMolBlock(mol)
    sdf_path = tmp_path / "ethanol.sdf"
    sdf_path.write_text(mol_block + "\n$$$$\n", encoding="utf-8")

    # Minimal valid Tripos MOL2 block for methane with explicit hydrogens.
    mol2_block = "\n".join(
        [
            "@<TRIPOS>MOLECULE",
            "methane",
            " 5 4 0 0 0",
            "SMALL",
            "NO_CHARGES",
            "",
            "@<TRIPOS>ATOM",
            "      1 C1          0.0000    0.0000    0.0000 C.3       1 LIG         0.0000",
            "      2 H1          0.6290    0.6290    0.6290 H         1 LIG         0.0000",
            "      3 H2         -0.6290   -0.6290    0.6290 H         1 LIG         0.0000",
            "      4 H3         -0.6290    0.6290   -0.6290 H         1 LIG         0.0000",
            "      5 H4          0.6290   -0.6290   -0.6290 H         1 LIG         0.0000",
            "@<TRIPOS>BOND",
            "     1     1     2 1",
            "     2     1     3 1",
            "     3     1     4 1",
            "     4     1     5 1",
            "",
        ]
    )

    # Act
    from_path = struct.read_ligand(sdf_path)
    from_str_path = struct.read_ligand(str(sdf_path))
    from_mol = struct.read_ligand(mol_block, fmt="mol")
    from_mol2 = struct.read_ligand(mol2_block, fmt="mol2")

    # Assert
    assert struct.strip_hydrogens(from_path).GetNumAtoms() == 3
    assert struct.strip_hydrogens(from_str_path).GetNumAtoms() == 3
    assert struct.strip_hydrogens(from_mol).GetNumAtoms() == 3
    assert struct.strip_hydrogens(from_mol2).GetNumAtoms() == 1


def test_read_ligand_round_trips_meeko_pdbqt_and_refuses_corrupt_pdbqt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PDBQT reading must reconstruct bond orders via meeko and raise
    StructureError when meeko fails or yields no molecule."""
    # Arrange: generate a real meeko PDBQT with REMARK SMILES.
    from biokit.dock import prepare_ligand

    pdbqt_text = prepare_ligand(BENZOIC_ACID)

    # Act: valid round-trip
    restored = struct.read_ligand(pdbqt_text, fmt="pdbqt")

    # Assert: benzoic acid has 9 heavy atoms and preserved aromaticity.
    heavy = struct.strip_hydrogens(restored)
    assert heavy.GetNumAtoms() == 9
    assert any(b.GetIsAromatic() for b in heavy.GetBonds())

    # Act / Assert: PDBQT without REMARK SMILES -> no reconstructable ligand
    import meeko

    monkeypatch.setattr(meeko.RDKitMolCreate, "from_pdbqt_mol", staticmethod(lambda _p: [None]))
    with pytest.raises(struct.StructureError, match="no reconstructable ligand"):
        struct.read_ligand(pdbqt_text, fmt="pdbqt")

    # Act / Assert: meeko raises -> wrapped as StructureError
    def explode(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("corrupt pdbqt")

    monkeypatch.setattr(meeko.PDBQTMolecule, "from_file", staticmethod(explode))
    with pytest.raises(struct.StructureError, match="meeko could not read the PDBQT pose"):
        struct.read_ligand(pdbqt_text, fmt="pdbqt")


def test_assign_bond_orders_wraps_rdkit_value_error_as_structure_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When RDKit raises ValueError during bond-order assignment, callers
    must get StructureError naming the template SMILES."""
    # Arrange
    mol = _embedded(BENZOIC_ACID)
    monkeypatch.setattr(
        AllChem,
        "AssignBondOrdersFromTemplate",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("no matching substructure")),
    )

    # Act / Assert
    with pytest.raises(struct.StructureError, match="does not match the template SMILES"):
        struct.assign_bond_orders(mol, BENZOIC_ACID)


def test_backbone_skips_remarks_non_standard_residues_corrupt_lines_and_altlocs() -> None:
    """Real PDBs carry headers, ligand CA atoms, malformed records, and
    altloc duplicates; backbone() keeps one clean C-alpha per residue."""
    # Arrange
    pdb = "\n".join(
        [
            "REMARK ignored",
            "ATOM      1  CA  LIG A   1       0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      2  CA  ALA A bad       0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      3  CA  ALA A   1       0.000   0.000   0.000  0.50 20.00           C",
            "ATOM      4  CA  ALA A   1       9.000   9.000   9.000  0.50 20.00           C",
            "ATOM      5  CA  GLY A   2       3.800   0.000   0.000  1.00 20.00           C",
        ]
    )

    # Act
    trace = struct.backbone(pdb)

    # Assert: altloc duplicate at residue 1 dropped, first coordinate kept.
    assert trace.sequence == "AG"
    assert trace.residue_numbers == (1, 2)
    assert trace.coordinates[0] == pytest.approx([0.0, 0.0, 0.0])


def test_disagreement_render_reports_when_no_residues_exceed_cutoff() -> None:
    """When structures agree everywhere, render() produces a single clean summary."""
    # Arrange
    chain = _ca_chain(8)
    report = struct.disagreement(chain, chain, cutoff=5.0)

    # Act
    rendered = report.render()

    # Assert
    assert "nowhere above 5.0 A" in rendered
    assert "8 residues" in rendered


def test_disagreement_refuses_fewer_than_three_aligned_residues() -> None:
    """Superposition requires at least three aligned C-alpha atoms."""
    # Arrange
    reference = _ca_chain(10)
    short = "\n".join(
        f"ATOM  {i:5d}  CA  TRP B{i:4d}    {i * 3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00"
        for i in range(1, 3)
    )

    # Act / Assert
    with pytest.raises(struct.StructureError, match="same protein"):
        struct.disagreement(reference, short)


def test_centroid_and_bounding_box_refuse_molecules_without_3d_coordinates() -> None:
    """Both geometry helpers must raise StructureError on 2-D/coordinate-less molecules."""
    # Arrange
    flat = Chem.MolFromSmiles("CCO")

    # Act / Assert
    with pytest.raises(struct.StructureError, match="no 3-D coordinates"):
        struct.centroid(flat)
    with pytest.raises(struct.StructureError, match="no 3-D coordinates"):
        struct.bounding_box(flat)


def test_centroid_averages_each_heavy_atom_axis_independently() -> None:
    """centroid() must return the 3-D per-axis mean of heavy atoms only."""
    # Arrange: 3 heavy atoms with distinct x/y/z scales plus an explicit H far away.
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    conf = Chem.Conformer(mol.GetNumAtoms())
    heavy_coords = [(1.0, 10.0, 100.0), (3.0, 20.0, 200.0), (5.0, 30.0, 300.0)]
    heavy_idx = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            conf.SetAtomPosition(atom.GetIdx(), (999.0, 999.0, 999.0))
        else:
            conf.SetAtomPosition(atom.GetIdx(), heavy_coords[heavy_idx])
            heavy_idx += 1
    mol.AddConformer(conf, assignId=True)

    # Act
    centre = struct.centroid(mol)

    # Assert
    assert centre.shape == (3,)
    assert centre == pytest.approx([3.0, 20.0, 200.0])


def test_contacts_ignores_non_atom_non_standard_corrupt_lines_and_keeps_nearest_atom() -> None:
    """contacts() must report one entry per standard residue using its closest
    atom, even when a later atom in the same residue is farther away."""
    # Arrange
    pdb = "\n".join(
        [
            "REMARK header",
            "ATOM      1  CA  LIG A   1       0.100   0.000   0.000  1.00 20.00           C",
            "ATOM      2  CA  ALA A bad       0.100   0.000   0.000  1.00 20.00           C",
            "ATOM      3  CA  ALA A   1       1.000   0.000   0.000  1.00 20.00           C",
            "ATOM      4  CB  ALA A   1       3.500   0.000   0.000  1.00 20.00           C",
        ]
    )

    # Act
    found = struct.contacts(pdb, [(0.0, 0.0, 0.0)], cutoff=4.0)

    # Assert: ALA 1 appears once with distance 1.0 (not overwritten by CB at 3.5).
    assert len(found) == 1
    assert found[0]["residue_name"] == "ALA"
    assert found[0]["min_distance"] == pytest.approx(1.0)
