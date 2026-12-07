"""RDKit's dynamically built modules, typed as what they are.

RDKit fills ``Descriptors``, ``Lipinski``, ``AllChem`` and ``RDLogger`` at
import time, and the ``rdkit-stubs`` it ships describe only part of them, so
mypy reports ``Descriptors.MolWt`` as missing although every RDKit build has
it. Typing these few modules as ``Any`` in one place keeps that blind spot
here, rather than switching ``attr-defined`` off for every module that does
chemistry.
"""

from __future__ import annotations

from typing import Any

from rdkit import RDLogger as _RDLogger
from rdkit.Chem import AllChem as _AllChem
from rdkit.Chem import Crippen as _Crippen
from rdkit.Chem import Descriptors as _Descriptors
from rdkit.Chem import Lipinski as _Lipinski

AllChem: Any = _AllChem
Crippen: Any = _Crippen
Descriptors: Any = _Descriptors
Lipinski: Any = _Lipinski
RDLogger: Any = _RDLogger

__all__ = ["AllChem", "Crippen", "Descriptors", "Lipinski", "RDLogger"]
