# Changelog

## 0.2.1

Hardening release: version 0.2.0->0.2.1; README install snippet version synced; README related-crates cross-links.

## 0.2.0

- The nerve lists every set of covers that share a point. It used to stop at four covers.
- NaN, mismatched dimensions and non-finite radii are errors. Coordinates beyond the first mismatch used to be ignored.
- Large simplices no longer take factorial time. Sizes are capped, with an error.
- `SimplicialComplex::new`, `boundary_matrix`, `betti_numbers` and `NerveConstruction::from_covers` return `Result`.
- Betti numbers use sparse column reduction.
- The documentation says what is built: a nearest-`k` landmark complex, not the de Silva and Carlsson witness complex.

The repository's default branch also held modules of the 0.1.0 line (`PointCloud`, persistence, bottleneck, mapper, stability). They are not part of this release and remain in the git history.

## 0.1.0

First release.
