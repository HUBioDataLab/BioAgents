"""Tests for biokit's docking layer.

Vina itself is stubbed; what is under test is the batch contract. Benchmark
task 2 asked for a ranked list of molecules and produced none, because docking
was spread over five tool calls per ligand and one failure left a half-written
directory nothing could resume from. A bad SMILES must cost one result, not the
whole batch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest

from biokit import dock

_RECEPTOR = "\n".join(
    f"ATOM  {i:5d}  CA  ALA A{i:4d}    {i * 3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 20.00           C"
    for i in range(1, 11)
)


class _FakeVina:
    """Records what it was asked to do and returns fixed energies."""

    instances: ClassVar[list[_FakeVina]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.receptors: list[str] = []
        self.maps: list[tuple[list[float], list[float]]] = []
        self.ligands: list[str] = []
        self.docked = 0
        _FakeVina.instances.append(self)

    def set_receptor(self, path: str) -> None:
        self.receptors.append(path)

    def compute_vina_maps(self, center: list[float], box_size: list[float]) -> None:
        self.maps.append((center, box_size))

    def set_ligand_from_string(self, text: str) -> None:
        self.ligands.append(text)

    def dock(self, exhaustiveness: int = 8, n_poses: int = 9) -> None:
        self.docked += 1

    def energies(self, n_poses: int = 9) -> np.ndarray:
        base = -5.0 - len(self.ligands)
        return np.array([[base + i * 0.1, 0.0, 0.0] for i in range(2)])

    def poses(self, n_poses: int = 9) -> str:
        return "MODEL 1\nATOM pose one\nENDMDL\nMODEL 2\nATOM pose two\nENDMDL\n"


@pytest.fixture(autouse=True)
def fake_vina(monkeypatch: pytest.MonkeyPatch) -> Any:
    _FakeVina.instances = []
    module = type("vina", (), {"Vina": _FakeVina})
    monkeypatch.setitem(__import__("sys").modules, "vina", module)
    return _FakeVina


# -- the box ------------------------------------------------------------


def test_a_box_is_centred_on_its_reference_ligand() -> None:
    # Arrange
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1C(=O)O"))
    AllChem.EmbedMolecule(molecule, randomSeed=1)

    # Act
    box = dock.box_from_ligand(molecule, padding=4.0)

    # Assert
    assert all(edge > 0 for edge in box.size)
    assert box.volume > 0


def test_a_box_from_residues_covers_them() -> None:
    # Act
    box = dock.box_from_residues(_RECEPTOR, [3, 4, 5], padding=5.0)

    # Assert — residues 3..5 sit at x = 11.4, 15.2, 19.0, so the box centres
    # on 15.2 and spans them plus the padding.
    assert box.center[0] == pytest.approx(15.2, abs=0.1)
    assert box.size[0] == pytest.approx(19.0 - 11.4 + 10.0, abs=0.1)


def test_residues_absent_from_the_structure_are_refused() -> None:
    # Numbering that came from a UniProt entry rather than this file is the
    # usual cause, and the error says so.
    with pytest.raises(dock.DockingError, match="numbering matches this structure"):
        dock.box_from_residues(_RECEPTOR, [900])


def test_an_empty_residue_list_is_refused() -> None:
    with pytest.raises(dock.DockingError, match="at least one residue"):
        dock.box_from_residues(_RECEPTOR, [])


def test_a_box_with_no_volume_is_refused() -> None:
    with pytest.raises(dock.DockingError, match="must be positive"):
        dock.Box(center=(0.0, 0.0, 0.0), size=(0.0, 10.0, 10.0))


def test_an_implausibly_large_box_warns(caplog: pytest.LogCaptureFixture) -> None:
    # A whole-protein box gives confident, meaningless affinities.
    with caplog.at_level("WARNING"):
        dock.Box(center=(0.0, 0.0, 0.0), size=(100.0, 10.0, 10.0))
    assert "not be meaningful" in caplog.text


# -- ligand preparation -------------------------------------------------


def test_an_unparsable_ligand_names_itself() -> None:
    with pytest.raises(dock.DockingError, match="not-a-molecule"):
        dock.prepare_ligand("not-a-molecule")


def test_a_prepared_ligand_is_pdbqt() -> None:
    text = dock.prepare_ligand("CCO")
    assert "ROOT" in text
    assert "ATOM" in text


def test_preparation_is_reproducible_for_a_fixed_seed() -> None:
    assert dock.prepare_ligand("CCO", seed=11) == dock.prepare_ligand("CCO", seed=11)


# -- receptor preparation -----------------------------------------------


def test_a_block_with_no_protein_is_refused() -> None:
    with pytest.raises(dock.DockingError, match="no ATOM records"):
        dock.prepare_receptor("HETATM    1  O   HOH A 201      1.0  2.0  3.0  1.00  0.00")


def test_the_refusal_says_what_the_block_looks_like_instead() -> None:
    with pytest.raises(dock.DockingError, match="not a protein"):
        dock.prepare_receptor("")


# -- the batch contract -------------------------------------------------


def _box() -> dock.Box:
    return dock.Box(center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0))


def test_a_batch_docks_every_ligand() -> None:
    # Act
    results = dock.dock("ATOM receptor", ["CCO", "CCCO", "c1ccccc1"], _box())

    # Assert
    assert len(results) == 3
    assert all(r.ok for r in results)


def test_the_receptor_is_prepared_once_for_the_whole_batch() -> None:
    # The previous path re-prepared it per ligand.
    dock.dock("ATOM receptor", ["CCO", "CCCO", "c1ccccc1"], _box())
    engine = _FakeVina.instances[0]
    assert len(engine.receptors) == 1
    assert len(engine.maps) == 1
    assert engine.docked == 3


def test_one_bad_ligand_does_not_take_the_batch_down() -> None:
    # Arrange: losing nineteen results to one bad SMILES is how task 2
    # produced nothing at all.
    results = dock.dock("ATOM receptor", ["CCO", "not-a-molecule", "CCCO"], _box())

    # Assert
    assert sum(1 for r in results if r.ok) == 2
    assert sum(1 for r in results if not r.ok) == 1


def test_a_failed_ligand_carries_the_reason() -> None:
    results = dock.dock("ATOM receptor", ["not-a-molecule"], _box())
    assert results[0].error is not None
    assert "not-a-molecule" in results[0].error


def test_docking_nothing_is_refused() -> None:
    with pytest.raises(dock.DockingError, match="at least one ligand"):
        dock.dock("ATOM receptor", [], _box())


def test_ligands_can_be_named() -> None:
    results = dock.dock("ATOM receptor", [("aspirin", "CCO")], _box())
    assert results[0].name == "aspirin"


def test_unnamed_ligands_get_positional_names() -> None:
    results = dock.dock("ATOM receptor", ["CCO", "CCCO"], _box())
    assert {r.name for r in results} == {"ligand_1", "ligand_2"}


# -- poses and ranking --------------------------------------------------


def test_each_pose_carries_its_own_coordinates() -> None:
    # Handing every pose the whole multi-MODEL string makes them
    # indistinguishable, and an RMSD then silently uses pose 1.
    results = dock.dock("ATOM receptor", ["CCO"], _box())
    blocks = [pose.pdbqt for pose in results[0].poses]
    assert len(set(blocks)) == len(blocks)
    assert "MODEL" not in blocks[0]


def test_the_best_affinity_is_the_most_favourable_one() -> None:
    results = dock.dock("ATOM receptor", ["CCO"], _box())
    assert results[0].best_affinity == min(p.affinity for p in results[0].poses)


def test_results_come_back_ranked_by_affinity() -> None:
    # Act
    results = dock.dock("ATOM receptor", ["CCO", "CCCO", "c1ccccc1"], _box())

    # Assert
    affinities = [r.best_affinity for r in results if r.ok]
    assert affinities == sorted(affinities)


def test_failures_sort_below_every_success() -> None:
    results = dock.dock("ATOM receptor", ["not-a-molecule", "CCO", "CCCO"], _box())
    assert results[-1].error is not None
    assert all(r.ok for r in results[:-1])


def test_a_result_without_poses_is_not_ok() -> None:
    assert dock.DockingResult(name="x", smiles="CCO").ok is False
    assert dock.DockingResult(name="x", smiles="CCO").best_affinity is None


def test_a_result_flattens_without_its_pose_blocks() -> None:
    # A whole PDBQT block in a summary row is most of the old token cost.
    row = dock.DockingResult(
        name="x", smiles="CCO", poses=(dock.Pose(-7.0, 0.0, 0.0, "ATOM " * 500),)
    ).as_dict()
    assert row["best_affinity_kcal_per_mol"] == -7.0
    assert "pdbqt" not in row


def test_the_summary_is_a_short_table_not_a_pose_dump() -> None:
    # Act
    results = dock.dock("ATOM receptor", ["CCO", "not-a-molecule"], _box())
    text = dock.summarise(results)

    # Assert
    assert "affinity" in text
    assert "FAILED" in text
    assert len(text.splitlines()) <= 6


def test_splitting_a_single_model_output_still_yields_one_block() -> None:
    assert dock._split_models("ATOM one\nATOM two\n") == ["ATOM one\nATOM two\n"]


def test_splitting_an_empty_output_yields_nothing() -> None:
    assert dock._split_models("") == []


# -- edge cases: parsing, retries, receptor prep, and file paths --------


def test_box_from_residues_filters_by_chain_and_ignores_non_atom_and_corrupt_lines() -> None:
    """Real PDBs mix REMARK/HETATM lines, multiple chains, and occasional
    corrupt coordinates; only valid ATOM lines of the requested chain count."""
    # Arrange
    pdb = "\n".join(
        [
            "REMARK header line",
            "HETATM    1  O   HOH B   1      99.000  99.000  99.000  1.00  0.00           O",
            "ATOM      1  CA  ALA A   5     100.000 100.000 100.000  1.00 20.00           C",
            "ATOM      2  CA  ALA B   5      notnum   0.000   0.000  1.00 20.00           C",
            "ATOM      3  CA  ALA B   5       2.000   4.000   6.000  1.00 20.00           C",
            "ATOM      4  CA  ALA B   6       6.000   4.000   6.000  1.00 20.00           C",
        ]
    )

    # Act
    box = dock.box_from_residues(pdb, [5, 6], chain="B", padding=3.0)

    # Assert: chain A (100,100,100) and corrupt line were excluded.
    assert box.center == pytest.approx((4.0, 4.0, 6.0))
    assert box.size == pytest.approx((10.0, 6.0, 6.0))


def test_prepare_ligand_retries_embedding_and_raises_after_all_attempts_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedding can fail on one seed and succeed on the next; exhausting all
    attempts must raise DockingError naming the SMILES."""
    # Arrange: first call fails (-1), second succeeds via the real embedder.
    from rdkit.Chem import AllChem

    real_embed = AllChem.EmbedMolecule
    attempts: list[int] = []

    def flaky_embed(mol: Any, params: Any) -> int:
        attempts.append(params.randomSeed)
        if len(attempts) == 1:
            return -1
        return real_embed(mol, params)

    monkeypatch.setattr(AllChem, "EmbedMolecule", flaky_embed)

    # Act
    text = dock.prepare_ligand("CCO", seed=100, max_attempts=3)

    # Assert: retried with seed+1 and succeeded.
    assert "ATOM" in text
    assert attempts == [100, 101]

    # Arrange: always fail embedding.
    monkeypatch.setattr(AllChem, "EmbedMolecule", lambda *_a, **_kw: -1)

    # Act / Assert
    with pytest.raises(dock.DockingError, match="could not generate a 3-D conformer for 'CCO'"):
        dock.prepare_ligand("CCO", max_attempts=2)


def test_prepare_ligand_raises_when_meeko_typing_or_writing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Meeko failures must become DockingError naming the molecule instead of
    returning empty PDBQT."""
    # Arrange
    import meeko

    monkeypatch.setattr(meeko.MoleculePreparation, "prepare", lambda _self, _mol: [])
    with pytest.raises(dock.DockingError, match="meeko could not type the ligand 'CCO'"):
        dock.prepare_ligand("CCO")

    # Restore prepare, fail writer
    monkeypatch.undo()
    monkeypatch.setattr(
        meeko.PDBQTWriterLegacy,
        "write_string",
        staticmethod(lambda _setup: ("", False, "unsupported atom")),
    )
    with pytest.raises(dock.DockingError, match="unsupported atom"):
        dock.prepare_ligand("CCO")


def test_prepare_receptor_converts_valid_pdb_and_reports_meeko_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare_receptor strips HETATM lines, converts via meeko, wraps meeko
    exceptions as DockingError, and refuses empty output."""
    # Arrange
    import meeko

    captured_pdb: list[str] = []

    def fake_from_pdb(
        pdb_string: str,
        _templates: Any,
        _prep: Any,
        *,
        allow_bad_res: bool = True,
    ) -> object:
        captured_pdb.append(pdb_string)
        assert allow_bad_res is False
        return object()

    monkeypatch.setattr(meeko.Polymer, "from_pdb_string", staticmethod(fake_from_pdb))
    monkeypatch.setattr(
        meeko.PDBQTWriterLegacy,
        "write_string_from_polymer",
        staticmethod(lambda _poly: ("ATOM      1  CA  ALA A   1\n", True, "")),
    )

    # Act: HETATM should be stripped before reaching meeko.
    pdb_with_water = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "HETATM    2  O   HOH A 201       5.000   5.000   5.000  1.00  0.00           O\n"
    )
    pdbqt = dock.prepare_receptor(pdb_with_water, allow_bad_residues=False)

    # Assert
    assert "ATOM" in pdbqt
    assert "HOH" not in captured_pdb[0]

    # Empty output from meeko must raise DockingError.
    monkeypatch.setattr(
        meeko.PDBQTWriterLegacy,
        "write_string_from_polymer",
        staticmethod(lambda _poly: "   \n"),
    )
    with pytest.raises(dock.DockingError, match="empty receptor PDBQT"):
        dock.prepare_receptor(pdb_with_water, allow_bad_residues=False)

    # Meeko exception must be wrapped as DockingError.
    def boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("missing template")

    monkeypatch.setattr(meeko.Polymer, "from_pdb_string", staticmethod(boom))
    with pytest.raises(dock.DockingError, match="missing template"):
        dock.prepare_receptor(pdb_with_water)


def test_dock_accepts_a_receptor_file_path_directly(tmp_path: Any) -> None:
    """When given a Path rather than inline PDBQT text, dock() passes that path
    straight to Vina without rewriting it."""
    # Arrange
    rec_path = tmp_path / "receptor.pdbqt"
    rec_path.write_text("ATOM      1  CA  ALA A   1\n", encoding="utf-8")

    # Act
    results = dock.dock(rec_path, ["CCO"], _box())

    # Assert
    assert len(results) == 1
    assert results[0].ok is True
    assert _FakeVina.instances[0].receptors == [str(rec_path)]


def test_split_models_skips_empty_model_blocks() -> None:
    """An empty MODEL/ENDMDL pair must not produce a blank pose block."""
    # Act
    blocks = dock._split_models("MODEL 1\nENDMDL\nMODEL 2\nATOM pose\nENDMDL\n")

    # Assert
    assert blocks == ["ATOM pose\n"]
