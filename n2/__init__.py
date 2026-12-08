"""N2: publication-oriented extension of MTC-CFU (branch n2-publication, started 4 Dec 2026).

Exploratory until a separate N2 freeze document exists. The frozen algorithm n1/mtc_cfu.py (commit 00fe0b8)
is imported and never edited; every new variant lives in n2/mtc2.py.
"""
import src  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch is imported)
