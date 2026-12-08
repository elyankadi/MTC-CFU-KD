"""RC-1: paper-faithful CFU accuracy-level reproduction check (isolated package).

Approved scope: DR-2' to DR-5' (20 Nov 2026); DR-6' authorizes implementation only.
Nothing in this package edits an accepted `src/` file, a frozen config or
`configs/seeds.json`. Accepted functions are called unchanged.

`src` is imported first so that CUBLAS_WORKSPACE_CONFIG is set before torch (D6).
"""
import src  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch is imported)

BASE_COMMIT = "f089c65bb2d031eaeb38863a0ce0308ce76856ca"
