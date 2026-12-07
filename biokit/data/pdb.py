"""RCSB PDB access: structure download, chain and ligand extraction.

Task 1 and task 2 both start here. A benchmark run lost its structure entirely
because the tool call that fetched it dropped the ``pdb_id`` argument three
times in a row and the agent could not see why; a plain function with a required
positional parameter cannot fail that way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from biokit._http import HttpClient, HttpError

if TYPE_CHECKING:
    from pathlib import Path

FILES_HOST = "files.rcsb.org"
DATA_HOST = "data.rcsb.org"

#: HETATM residues that are solvent, buffer or ions rather than a real ligand.
#: Without this filter the "ligand" of a structure is usually a water molecule.
NON_LIGAND_RESIDUES = frozenset(
    {
        "HOH",
        "WAT",
        "DOD",
        "SO4",
        "PO4",
        "GOL",
        "EDO",
        "PEG",
        "MPD",
        "ACT",
        "FMT",
        "CL",
        "NA",
        "K",
        "MG",
        "CA",
        "ZN",
        "MN",
        "FE",
        "CU",
        "NI",
        "CD",
        "HG",
        "IOD",
        "BR",
        "TRS",
        "EPE",
        "MES",
        "DMS",
        "IMD",
        "NH4",
        "CO3",
        "NO3",
    }
)

_THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "MSE": "M",
}


def element_of(atom_name: str) -> str:
    """Infer an element symbol from a PDB atom name.

    Only used when the file omits the element column, which older depositions
    and most docking outputs do. Without an element RDKit refuses to read the
    block at all, so guessing badly here is better than not guessing.
    """
    name = atom_name.strip()
    if not name:
        return "C"
    if len(name) >= 2 and name[:2].upper() in {"CL", "BR", "ZN", "FE", "MG", "MN", "NA", "SE"}:
        return name[:2].capitalize()
    head = name.lstrip("0123456789")
    return (head[0] if head else "C").upper()


def _identifier(pdb_id: str) -> str:
    """The four-character code, lower-cased, or a message naming the mistake."""
    code = str(pdb_id).strip().lower()
    if len(code) != 4 or not code.isalnum():
        raise ValueError(f"{pdb_id!r} is not a PDB id (expected four characters, e.g. 4GV1)")
    return code


@dataclass(frozen=True)
class Entity:
    """A polymer in a structure, as the depositor annotated it.

    The authoritative answer to "what protein is this?". Task 1's agent read
    4GV1's chain A, recognised a glycine-rich loop, and reported "a CDK-family
    kinase, consistent with 4gv1 = CDK6" -- which then named the Boltz run and
    reached the final write-up. It is AKT1, and RCSB says so in one call.
    """

    entity_id: str
    name: str
    chains: tuple[str, ...] = ()
    uniprot_ids: tuple[str, ...] = ()
    organism: str = ""

    def render(self) -> str:
        """One line, ready to put in an answer."""
        parts = [self.name or f"entity {self.entity_id}"]
        if self.chains:
            parts.append(f"chain{'s' if len(self.chains) > 1 else ''} {', '.join(self.chains)}")
        if self.uniprot_ids:
            parts.append(f"UniProt {', '.join(self.uniprot_ids)}")
        if self.organism:
            parts.append(self.organism)
        return " | ".join(parts)


@dataclass(frozen=True)
class Ligand:
    """A non-solvent HETATM group found in a structure."""

    residue_name: str
    chain: str
    residue_number: int
    atom_count: int
    atoms: tuple[tuple[str, float, float, float], ...]
    #: Element symbol per atom, parallel to ``atoms``. Empty means "infer".
    elements: tuple[str, ...] = ()

    @property
    def symbols(self) -> tuple[str, ...]:
        """Element symbols, inferred from the atom names when absent."""
        if len(self.elements) == len(self.atoms):
            return self.elements
        return tuple(element_of(name) for name, *_ in self.atoms)

    @property
    def heavy_atom_count(self) -> int:
        """Atoms excluding hydrogens — the count an RMSD is reported over."""
        return sum(1 for symbol in self.symbols if symbol != "H")

    def to_pdb_block(self) -> str:
        """Render the ligand back out as HETATM records.

        The element column (77-78) is written. Omitting it is not cosmetic:
        RDKit refuses the whole block with "cannot determine element", so a
        ligand extracted here could not be read back for an RMSD at all.
        """
        lines = []
        symbols = self.symbols
        for index, (name, x, y, z) in enumerate(self.atoms, start=1):
            lines.append(
                f"HETATM{index:5d} {name:<4} {self.residue_name:>3} {self.chain}"
                f"{self.residue_number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                f"          {symbols[index - 1].upper():>2}"
            )
        return "\n".join(lines) + "\nEND\n"


def _require_structure(pdb_text: str, caller: str) -> None:
    """Refuse text that is plainly not a PDB file.

    These functions take a structure's *contents*, and the four-character
    id is the obvious thing to pass instead. Parsing it found no ATOM
    records and returned an empty result, which reads as "this structure
    has no protein" rather than "that was not a structure" -- a wrong fact
    with no traceback behind it, which is the expensive kind for an agent.
    """
    if any(line.startswith(("ATOM  ", "HETATM")) for line in pdb_text.splitlines()):
        return
    sample = pdb_text.strip()[:40] or "(empty)"
    raise ValueError(
        f"{caller} takes the contents of a PDB file, and {sample!r} has no ATOM or "
        "HETATM records. If that is an entry id, fetch it first: "
        "Pdb.chain_sequences(Pdb().fetch(id))."
    )


class Pdb:
    """Client for RCSB structure files and metadata."""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.http = HttpClient(
            allowed_hosts=[FILES_HOST, DATA_HOST],
            cache_dir=cache_dir,
            rate_limits={FILES_HOST: 0.05, DATA_HOST: 0.05},
        )

    def fetch(self, pdb_id: str, *, fmt: str = "pdb") -> str:
        """Download a structure file.

        Args:
            pdb_id: Four-character identifier, case-insensitive.
            fmt: ``pdb`` or ``cif``. Large structures exist only as ``cif``.
        """
        code = _identifier(pdb_id)
        if fmt not in ("pdb", "cif"):
            raise ValueError(f"fmt must be 'pdb' or 'cif', not {fmt!r}")
        try:
            return self.http.get_text(
                f"https://{FILES_HOST}/download/{code}.{fmt}", cache_ttl=2_592_000
            )
        except HttpError as exc:
            if exc.status == 404 and fmt == "pdb":
                raise HttpError(
                    f"{code.upper()} has no legacy PDB file (it is probably too large). "
                    "Retry with fmt='cif'.",
                    status=404,
                ) from exc
            raise

    def save(self, pdb_id: str, directory: Path | str, *, fmt: str = "pdb") -> Path:
        """Write a structure to ``<directory>/<PDB_ID>.<fmt>``, upper-cased; return it.

        Upper case because that is how the PDB writes an identifier, so
        ``save("4gv1", work)`` leaves ``work/4GV1.pdb``. Use the returned
        path rather than rebuilding the name from the id you passed in.
        """
        from pathlib import Path as _Path

        text = self.fetch(pdb_id, fmt=fmt)
        out_dir = _Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{str(pdb_id).strip().upper()}.{fmt}"
        path.write_text(text, encoding="utf-8")
        return path

    # -- parsing --------------------------------------------------------

    @staticmethod
    def chain_sequences(pdb_text: str) -> dict[str, str]:
        """Return the one-letter sequence of each protein chain.

        Read from ATOM records rather than SEQRES, so the sequence matches the
        residues that are actually resolved in the structure.
        """
        _require_structure(pdb_text, "chain_sequences")
        chains: dict[str, list[str]] = {}
        seen: set[tuple[str, int, str]] = set()
        for line in pdb_text.splitlines():
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            residue = line[17:20].strip().upper()
            letter = _THREE_TO_ONE.get(residue)
            if letter is None:
                continue
            chain = line[21].strip() or "A"
            try:
                number = int(line[22:26])
            except ValueError:
                continue
            key = (chain, number, line[26].strip())
            if key in seen:
                continue
            seen.add(key)
            chains.setdefault(chain, []).append(letter)
        return {chain: "".join(letters) for chain, letters in chains.items()}

    @staticmethod
    def ligands(pdb_text: str, *, min_atoms: int = 6) -> list[Ligand]:
        """Return non-solvent HETATM groups, largest first.

        Args:
            min_atoms: Groups smaller than this are buffer fragments, not
                drug-like ligands.
        """
        _require_structure(pdb_text, "ligands")
        groups: dict[tuple[str, str, int], list[tuple[str, float, float, float]]] = {}
        symbols: dict[tuple[str, str, int], list[str]] = {}
        for line in pdb_text.splitlines():
            if not line.startswith("HETATM"):
                continue
            residue = line[17:20].strip().upper()
            if residue in NON_LIGAND_RESIDUES:
                continue
            chain = line[21].strip() or "A"
            try:
                number = int(line[22:26])
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            atom = line[12:16].strip()
            key = (residue, chain, number)
            groups.setdefault(key, []).append((atom, x, y, z))
            symbols.setdefault(key, []).append(line[76:78].strip() or element_of(atom))

        found = [
            Ligand(
                residue_name=residue,
                chain=chain,
                residue_number=number,
                atom_count=len(atoms),
                atoms=tuple(atoms),
                elements=tuple(symbols[(residue, chain, number)]),
            )
            for (residue, chain, number), atoms in groups.items()
            if len(atoms) >= min_atoms
        ]
        return sorted(found, key=lambda lig: lig.atom_count, reverse=True)

    # -- metadata -------------------------------------------------------

    def entry_metadata(self, pdb_id: str) -> dict[str, Any]:
        """Return the RCSB entry record (title, method, resolution, ...)."""
        data = self.http.get_json(
            f"https://{DATA_HOST}/rest/v1/core/entry/{str(pdb_id).strip().upper()}",
            cache_ttl=2_592_000,
        )
        if not isinstance(data, dict):
            raise TypeError(f"Unexpected RCSB response for {pdb_id}")
        return data

    def polymer_entities(self, pdb_id: str) -> list[Entity]:
        """Name each protein or nucleic acid in an entry, with its UniProt id.

        Ask this before saying what a structure is. Recognising a fold from
        its sequence is a guess, and a confident wrong one propagates: it
        names files, it reaches the write-up, and nothing downstream
        questions it.

        Returns:
            One :class:`Entity` per polymer, or ``[]`` for an entry that has
            none -- which is an answer, not a failure.
        """
        code = _identifier(pdb_id)
        entry = self.entry_metadata(code)
        identifiers = entry.get("rcsb_entry_container_identifiers") or {}
        return [
            self._entity(code, str(entity_id))
            for entity_id in (identifiers.get("polymer_entity_ids") or [])
        ]

    def _entity(self, code: str, entity_id: str) -> Entity:
        data = self.http.get_json(
            f"https://{DATA_HOST}/rest/v1/core/polymer_entity/{code.upper()}/{entity_id}",
            cache_ttl=2_592_000,
        )
        record = (data or {}).get("rcsb_polymer_entity") or {}
        identifiers = (data or {}).get("rcsb_polymer_entity_container_identifiers") or {}
        sources = (data or {}).get("rcsb_entity_source_organism") or []
        return Entity(
            entity_id=entity_id,
            name=str(record.get("pdbx_description") or "").strip(),
            chains=tuple(str(c) for c in (identifiers.get("auth_asym_ids") or [])),
            uniprot_ids=tuple(str(u) for u in (identifiers.get("uniprot_ids") or [])),
            organism=str((sources[0] or {}).get("scientific_name") or "") if sources else "",
        )

    def ligand_smiles(self, chem_comp_id: str) -> str | None:
        """Return the canonical SMILES RCSB holds for a chemical component.

        Preferred over inferring bonds from coordinates: the depositor's own
        definition is authoritative, and task 1 needs it to co-fold.
        """
        try:
            data = self.http.get_json(
                f"https://{DATA_HOST}/rest/v1/core/chemcomp/{str(chem_comp_id).strip().upper()}",
                cache_ttl=2_592_000,
            )
        except HttpError as exc:
            if exc.status == 404:
                return None
            raise
        descriptor = (data or {}).get("rcsb_chem_comp_descriptor") or {}
        # Stereochemistry first: a co-folding run that loses it predicts the
        # wrong enantiomer and the RMSD is meaningless.
        for key in ("SMILES_stereo", "SMILES"):
            value = descriptor.get(key)
            if value:
                return str(value)
        return None
