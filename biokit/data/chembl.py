"""ChEMBL access: target lookup, activity search, molecules and their SMILES.

Two things are carried over from the previous client because they were real
bugs found the hard way, and both silently returned *wrong* data rather than
failing:

- range filters need a double underscore (``standard_value__lte``). ChEMBL
  ignores unknown query parameters, so ``standard_value_lte`` quietly returned
  every potency instead of the bounded set;
- ``standard_type__in`` matches case-sensitively, so ``KI``/``KD`` hit only a
  fraction of the ``Ki``/``Kd`` records.

Two things are new, and both come from how the benchmark failed:

- :func:`search_activities` **requires a target**. The worst failure in the
  sweep was 1,925 requests paginating the entire activity table because the
  agent omitted ``target_chembl_id``; the schema allowed it, so nothing stopped
  it until the transcript hit 10.5M tokens. An un-targeted scan is now a
  ``ValueError`` that says what to pass.
- every list read goes through the capped paginator, so a result set larger
  than the cap comes back marked ``truncated`` instead of being walked to the
  end.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from biokit._http import HttpClient, HttpError, Page

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
HOST = "www.ebi.ac.uk"

#: ChEMBL refuses a page larger than this.
MAX_PAGE_SIZE = 1000
#: Molecule lookups are batched rather than issued one per id.
MOLECULE_BATCH_SIZE = 50

#: ChEMBL's canonical spelling of the common activity types. Filters are
#: case-sensitive, so a caller's "ki" must become "Ki" or it matches almost
#: nothing.
_CANONICAL_TYPES = {
    t.upper(): t for t in ("IC50", "Ki", "Kd", "EC50", "AC50", "GI50", "Potency", "Inhibition")
}

#: JSON field holding the records of each list endpoint.
_LIST_KEYS = {"activity": "activities", "molecule": "molecules", "target": "targets"}

_CHEMBL_ID_RE = re.compile(r"^CHEMBL\d+$")


def is_chembl_id(value: str) -> bool:
    """True if *value* looks like ``CHEMBL1234``."""
    return bool(_CHEMBL_ID_RE.match(str(value).strip().upper()))


def normalise_activity_types(activity_types: str | Sequence[str]) -> list[str]:
    """Map user spellings onto ChEMBL's, preserving order and dropping blanks."""
    raw = activity_types.split(",") if isinstance(activity_types, str) else list(activity_types)
    out: list[str] = []
    for item in raw:
        token = str(item).strip()
        if not token:
            continue
        canonical = _CANONICAL_TYPES.get(token.upper(), token)
        if canonical not in out:
            out.append(canonical)
    return out


def canonical_smiles(molecule: dict[str, Any]) -> str | None:
    """Pull the canonical SMILES out of a molecule record, if it has one."""
    return (molecule.get("molecule_structures") or {}).get("canonical_smiles") or None


class Chembl:
    """Client for the ChEMBL REST API."""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.http = HttpClient(
            allowed_hosts=[HOST],
            cache_dir=cache_dir,
            # EBI stalls under bursts; one request at a time is plenty here.
            rate_limits={HOST: 0.2},
        )

    # -- low level ------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        data = self.http.get_json(f"{BASE_URL}/{path}", params, cache_ttl=86_400)
        if not isinstance(data, dict):
            raise HttpError(f"Unexpected ChEMBL response for {path}: not an object")
        return data

    def _list(
        self,
        resource: str,
        params: dict[str, Any],
        *,
        max_records: int,
        max_pages: int,
    ) -> Page:
        """Read a paginated list endpoint under hard caps."""
        key = _LIST_KEYS.get(resource, f"{resource}s")
        page_size = min(int(params.get("limit", MAX_PAGE_SIZE)), MAX_PAGE_SIZE, max_records)

        def fetch(page_index: int) -> tuple[list[Any], int | None, bool]:
            data = self._get(
                f"{resource}.json",
                {**params, "limit": page_size, "offset": page_index * page_size},
            )
            records = data.get(key)
            if records is None:
                raise HttpError(f"Unexpected ChEMBL response for {resource}: no {key!r} field")
            meta = data.get("page_meta") or {}
            total = meta.get("total_count")
            return list(records), total, bool(meta.get("next"))

        return self.http.paginate(fetch, max_records=max_records, max_pages=max_pages)

    # -- targets --------------------------------------------------------

    def get_target(self, target_chembl_id: str) -> dict[str, Any] | None:
        """Return a target record, or None when ChEMBL has no such target."""
        try:
            return self._get(f"target/{target_chembl_id.strip().upper()}.json")
        except HttpError as exc:
            if exc.status == 404:
                return None
            raise

    def search_targets(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Free-text target search."""
        data = self._get("target/search.json", {"q": query, "limit": limit})
        return list(data.get("targets") or [])

    @staticmethod
    def _synonyms(target: dict[str, Any]) -> list[str]:
        """All names a target is known by, including gene symbols."""
        names = [str(target.get("pref_name") or "")]
        for component in target.get("target_components") or []:
            for synonym in component.get("target_component_synonyms") or []:
                value = synonym.get("component_synonym")
                if value:
                    names.append(str(value))
        return names

    @classmethod
    def score_target(
        cls, target: dict[str, Any], query: str, organism: str | None
    ) -> tuple[int, int, int]:
        """Rank a search hit against *query*. Higher sorts first.

        ChEMBL's own result order is not relevance-ranked: searching ``AKT1``
        returns the human AKT1 kinase **eighth**, behind a protein-protein
        interaction entry and four ``Proline-rich AKT1 substrate 1`` records
        across three species. A benchmark run took the first hit and spent ~324s
        discovering it had been handed the wrong protein.

        The decisive signal is an *exact* synonym match: the real AKT1 lists
        ``AKT1`` verbatim as a component synonym, while AKT1S1 only contains it.
        """
        wanted = query.strip().casefold()
        names = [name.strip().casefold() for name in cls._synonyms(target)]
        if any(name == wanted for name in names):
            name_score = 3
        elif any(name.replace(" ", "") == wanted.replace(" ", "") for name in names):
            name_score = 2
        elif any(wanted in name for name in names):
            name_score = 1
        else:
            name_score = 0

        organism_score = 1 if organism and target.get("organism") == organism else 0
        type_score = 1 if target.get("target_type") == "SINGLE PROTEIN" else 0
        return (name_score, organism_score, type_score)

    def resolve_target(
        self,
        target_chembl_id: str | None = None,
        target_name: str | None = None,
        *,
        organism: str | None = "Homo sapiens",
    ) -> dict[str, Any]:
        """Resolve a target by id, else by ranked name search.

        Raises:
            ValueError: when neither an id nor a name is supplied, or nothing
                matches.
        """
        if target_chembl_id and is_chembl_id(target_chembl_id):
            target = self.get_target(target_chembl_id)
            if target:
                return target
        if not target_name:
            raise ValueError(
                "No target resolved. Pass a valid target_chembl_id (CHEMBL...) "
                "or a target_name to search for."
            )

        candidates = self.search_targets(target_name)
        if not candidates:
            raise ValueError(f"ChEMBL has no target matching {target_name!r}")

        best = max(candidates, key=lambda t: self.score_target(t, target_name, organism))
        if self.score_target(best, target_name, organism)[0] == 0:
            raise ValueError(
                f"No ChEMBL target name matches {target_name!r}. Closest hits: "
                + ", ".join(
                    f"{t.get('target_chembl_id')} ({t.get('pref_name')})" for t in candidates[:5]
                )
            )
        return best

    # -- activities -----------------------------------------------------

    def search_activities(
        self,
        target_chembl_id: str,
        *,
        activity_types: str | Sequence[str] = "IC50",
        max_value_nM: float | None = None,  # nM is the unit's spelling  # noqa: N803
        max_records: int = 1000,
        max_pages: int = 10,
    ) -> Page:
        """Return bounded nM activities for one target.

        Only exact and upper-bounded relations (``=``, ``<``, ``<=``) are kept,
        since a ">" potency says nothing about how active a compound is.

        Args:
            target_chembl_id: Required. The whole-table scan this prevents cost
                one benchmark task its entire budget.
            activity_types: One or more types; spellings are normalised.
            max_value_nM: Keep only activities at or below this potency.
            max_records: Hard cap; the result reports whether it was hit.
            max_pages: Hard cap on requests issued.

        Raises:
            ValueError: if no target is given.
        """
        target = str(target_chembl_id or "").strip().upper()
        if not target:
            raise ValueError(
                "search_activities requires target_chembl_id. Scanning ChEMBL's whole "
                "activity table is never the right query — resolve the target first "
                "with resolve_target(target_name=...)."
            )
        if not is_chembl_id(target):
            raise ValueError(
                f"{target_chembl_id!r} is not a ChEMBL id (expected CHEMBL1234). "
                "Use resolve_target(target_name=...) to look one up."
            )

        params: dict[str, Any] = {
            "target_chembl_id": target,
            "standard_units": "nM",
            "standard_relation__in": "=,<,<=",
            "standard_value__isnull": "false",
        }
        types = normalise_activity_types(activity_types)
        if types:
            params["standard_type__in"] = ",".join(types)
        if max_value_nM is not None:
            # Double underscore: ChEMBL ignores unknown params, so the single
            # underscore spelling silently returns every potency.
            params["standard_value__lte"] = float(max_value_nM)

        return self._list("activity", params, max_records=max_records, max_pages=max_pages)

    # -- molecules ------------------------------------------------------

    def search_molecules(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Free-text molecule search by name or synonym."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("search_molecules requires a non-empty query.")
        data = self._get("molecule/search.json", {"q": cleaned, "limit": limit})
        return list(data.get("molecules") or [])

    @staticmethod
    def _molecule_synonyms(molecule: dict[str, Any]) -> list[str]:
        """Synonyms recorded on a ChEMBL molecule entry."""
        names: list[str] = []
        for entry in molecule.get("molecule_synonyms") or []:
            value = entry.get("molecule_synonym") or entry.get("synonyms")
            if value:
                names.append(str(value))
        return names

    @staticmethod
    def _max_phase(molecule: dict[str, Any]) -> float:
        """Numeric clinical phase (0.0 when absent or unparseable)."""
        raw = molecule.get("max_phase")
        if raw is None:
            return 0.0
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    @classmethod
    def score_molecule(cls, molecule: dict[str, Any], query: str) -> tuple[int, int, float]:
        """Rank a molecule search hit against *query*. Higher sorts first.

        Prefers exact ``pref_name`` matches over exact synonym matches over
        substring matches, then entries carrying a canonical SMILES, then
        higher clinical development phase (``max_phase``).
        """
        wanted = query.strip().casefold()
        pref = str(molecule.get("pref_name") or "").strip().casefold()
        synonyms = [syn.strip().casefold() for syn in cls._molecule_synonyms(molecule)]

        if pref == wanted:
            name_score = 3
        elif any(syn == wanted for syn in synonyms):
            name_score = 2
        elif wanted in pref or any(wanted in syn for syn in synonyms):
            name_score = 1
        else:
            name_score = 0

        smiles_score = 1 if canonical_smiles(molecule) else 0
        return (name_score, smiles_score, cls._max_phase(molecule))

    def resolve_molecule(self, name: str) -> dict[str, Any]:
        """Resolve a molecule by ChEMBL id or ranked name search; pair with canonical_smiles().

        Raises:
            ValueError: when *name* is blank, the ChEMBL id does not exist, or
                no search candidate matches *name*.
        """
        cleaned = name.strip()
        if not cleaned:
            raise ValueError(
                "No molecule resolved. Pass a compound name or a ChEMBL molecule id (CHEMBL...)."
            )
        if is_chembl_id(cleaned):
            mol_id = cleaned.upper()
            molecule = self.get_molecules([mol_id]).get(mol_id)
            if molecule is None:
                raise ValueError(f"ChEMBL has no molecule with id {mol_id!r}")
            return molecule

        candidates = self.search_molecules(cleaned)
        if not candidates:
            raise ValueError(f"ChEMBL has no molecule matching {cleaned!r}")

        best = max(candidates, key=lambda m: self.score_molecule(m, cleaned))
        if self.score_molecule(best, cleaned)[0] == 0:
            raise ValueError(
                f"No ChEMBL molecule name matches {cleaned!r}. Closest hits: "
                + ", ".join(
                    f"{m.get('molecule_chembl_id')} ({m.get('pref_name')})" for m in candidates[:5]
                )
            )
        return best

    def get_molecules(self, chembl_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Batch-fetch molecule records, keyed by ChEMBL id."""
        out: dict[str, dict[str, Any]] = {}
        unique = list(dict.fromkeys(i.strip().upper() for i in chembl_ids if i))
        for start in range(0, len(unique), MOLECULE_BATCH_SIZE):
            chunk = unique[start : start + MOLECULE_BATCH_SIZE]
            page = self._list(
                "molecule",
                {"molecule_chembl_id__in": ",".join(chunk), "limit": len(chunk)},
                max_records=len(chunk),
                max_pages=2,
            )
            for mol in page:
                mol_id = mol.get("molecule_chembl_id")
                if mol_id:
                    out[mol_id] = mol
        return out

    def active_inhibitors(
        self,
        target_chembl_id: str,
        *,
        limit: int = 10,
        max_value_nM: float = 1000.0,  # nM is the unit's spelling  # noqa: N803
        activity_types: str | Sequence[str] = ("IC50", "Ki", "Kd"),
    ) -> list[dict[str, Any]]:
        """Return the *limit* most potent inhibitors of a target, with SMILES.

        This is the shape benchmark task 2 needed: a short, ranked list of
        actives ready for docking, not a dump of every measurement.
        """
        activities = self.search_activities(
            target_chembl_id,
            activity_types=activity_types,
            max_value_nM=max_value_nM,
            max_records=max(limit * 50, 500),
        )

        best: dict[str, dict[str, Any]] = {}
        for record in activities:
            mol_id = record.get("molecule_chembl_id")
            value = record.get("standard_value")
            if not mol_id or value is None:
                continue
            try:
                potency = float(value)
            except (TypeError, ValueError):
                continue
            current = best.get(mol_id)
            if current is None or potency < current["standard_value_nM"]:
                best[mol_id] = {
                    "molecule_chembl_id": mol_id,
                    "standard_value_nM": potency,
                    "standard_type": record.get("standard_type"),
                    "standard_relation": record.get("standard_relation"),
                    "assay_chembl_id": record.get("assay_chembl_id"),
                }

        ranked = sorted(best.values(), key=lambda r: r["standard_value_nM"])[:limit]
        molecules = self.get_molecules([r["molecule_chembl_id"] for r in ranked])
        for row in ranked:
            molecule = molecules.get(row["molecule_chembl_id"], {})
            row["smiles"] = canonical_smiles(molecule)
            row["pref_name"] = molecule.get("pref_name")
        return [row for row in ranked if row.get("smiles")]
