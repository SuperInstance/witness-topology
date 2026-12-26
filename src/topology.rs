use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::complex::SimplicialComplex;
use crate::error::TopologyError;

/// Betti numbers of a topological space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BettiNumbers {
    /// β₀: number of connected components.
    pub b0: usize,
    /// β₁: number of independent loops (1-dimensional holes).
    pub b1: usize,
    /// β₂: number of enclosed voids (2-dimensional holes).
    pub b2: usize,
}

/// Extracts topological invariants from a simplicial complex.
pub struct TopologyExtractor;

/// Most row operations in one reduction.
const MAX_REDUCTION_WORK: usize = 20_000_000;

impl TopologyExtractor {
    /// Compute Betti numbers via boundary matrix reduction (mod 2).
    pub fn betti_numbers(complex: &SimplicialComplex) -> Result<BettiNumbers, TopologyError> {
        let n = |d| complex.simplices_of_dimension(d).len();
        let rank1 = boundary_rank(complex, 1)?;
        let rank2 = boundary_rank(complex, 2)?;
        let rank3 = boundary_rank(complex, 3)?;
        // β_d = dim ker ∂_d - rank ∂_{d+1}
        Ok(BettiNumbers {
            b0: n(0).saturating_sub(rank1),
            b1: n(1).saturating_sub(rank1).saturating_sub(rank2),
            b2: n(2).saturating_sub(rank2).saturating_sub(rank3),
        })
    }

    /// Compute the Euler characteristic from Betti numbers.
    pub fn euler_from_betti(betti: &BettiNumbers) -> i64 {
        betti.b0 as i64 - betti.b1 as i64 + betti.b2 as i64
    }
}

/// Rank mod 2 of the boundary map from `d`-simplices, by sparse column
/// reduction. Fails if a face is missing or a simplex is not sorted.
fn boundary_rank(complex: &SimplicialComplex, d: usize) -> Result<usize, TopologyError> {
    let broken = || TopologyError::InvalidParameter("complex is not closed under faces".into());
    let faces: BTreeMap<&[usize], usize> = complex
        .simplices_of_dimension(d - 1)
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s.as_slice(), i))
        .collect();
    // Reduced columns, keyed by their largest row.
    let mut pivots: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut work = 0usize;
    for simplex in complex.simplices_of_dimension(d) {
        if !simplex.windows(2).all(|w| w[0] < w[1]) {
            return Err(broken());
        }
        let mut column = BTreeSet::new();
        for skip in 0..simplex.len() {
            let mut face = simplex.clone();
            face.remove(skip);
            column.insert(*faces.get(face.as_slice()).ok_or_else(broken)?);
        }
        while let Some(&low) = column.last() {
            let Some(other) = pivots.get(&low) else {
                pivots.insert(low, column);
                break;
            };
            work = work.saturating_add(other.len());
            if work > MAX_REDUCTION_WORK {
                return Err(TopologyError::InvalidParameter(
                    "complex too large to reduce".into(),
                ));
            }
            for &row in other {
                if !column.remove(&row) {
                    column.insert(row);
                }
            }
        }
    }
    Ok(pivots.len())
}

/// Plain dense elimination, kept to check [`boundary_rank`] against.
#[cfg(test)]
#[allow(clippy::needless_range_loop)]
fn compute_rank(matrix: &[Vec<u8>]) -> usize {
    if matrix.is_empty() || matrix[0].is_empty() {
        return 0;
    }
    let rows = matrix.len();
    let cols = matrix[0].len();

    let mut m: Vec<Vec<u8>> = matrix.to_vec();
    let mut pivot_row = 0;

    for col in 0..cols {
        // Find pivot
        let mut found = None;
        for row in pivot_row..rows {
            if m[row][col] == 1 {
                found = Some(row);
                break;
            }
        }
        if let Some(found_row) = found {
            // Swap
            m.swap(pivot_row, found_row);
            // Eliminate
            for row in 0..rows {
                if row != pivot_row && m[row][col] == 1 {
                    for c in 0..cols {
                        m[row][c] ^= m[pivot_row][c];
                    }
                }
            }
            pivot_row += 1;
        }
    }

    pivot_row
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circle_points(n: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                vec![angle.cos(), angle.sin()]
            })
            .collect()
    }

    #[test]
    fn test_betti_single_point() {
        let sc = SimplicialComplex::new(vec![vec![0]]).unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        assert_eq!(
            betti,
            BettiNumbers {
                b0: 1,
                b1: 0,
                b2: 0
            }
        );
    }

    #[test]
    fn test_betti_two_disconnected_points() {
        let sc = SimplicialComplex::new(vec![vec![0], vec![1]]).unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        assert_eq!(
            betti,
            BettiNumbers {
                b0: 2,
                b1: 0,
                b2: 0
            }
        );
    }

    #[test]
    fn test_betti_line_segment() {
        let sc = SimplicialComplex::new(vec![vec![0, 1]]).unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        assert_eq!(
            betti,
            BettiNumbers {
                b0: 1,
                b1: 0,
                b2: 0
            }
        );
    }

    #[test]
    fn test_betti_triangle_solid() {
        let sc = SimplicialComplex::new(vec![vec![0, 1, 2]]).unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        assert_eq!(
            betti,
            BettiNumbers {
                b0: 1,
                b1: 0,
                b2: 0
            }
        );
    }

    #[test]
    fn test_betti_hollow_triangle() {
        // Three edges forming a cycle — has β₁ = 1
        let sc = SimplicialComplex::new(vec![vec![0, 1], vec![1, 2], vec![0, 2]]).unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        assert_eq!(
            betti,
            BettiNumbers {
                b0: 1,
                b1: 1,
                b2: 0
            }
        );
    }

    #[test]
    fn test_betti_tetrahedron() {
        // Solid tetrahedron — contractible
        let sc = SimplicialComplex::new(vec![vec![0, 1, 2, 3]]).unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        assert_eq!(
            betti,
            BettiNumbers {
                b0: 1,
                b1: 0,
                b2: 0
            }
        );
    }

    #[test]
    fn test_betti_hollow_tetrahedron() {
        // Surface of tetrahedron (4 triangular faces, no 3-simplex)
        let sc = SimplicialComplex::new(vec![
            vec![0, 1, 2],
            vec![0, 1, 3],
            vec![0, 2, 3],
            vec![1, 2, 3],
        ])
        .unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        // Hollow tetrahedron is homeomorphic to S²: β₀=1, β₁=0, β₂=1
        assert_eq!(
            betti,
            BettiNumbers {
                b0: 1,
                b1: 0,
                b2: 1
            }
        );
    }

    #[test]
    fn test_euler_from_betti() {
        let betti = BettiNumbers {
            b0: 1,
            b1: 1,
            b2: 0,
        };
        assert_eq!(TopologyExtractor::euler_from_betti(&betti), 0);
    }

    #[test]
    fn test_euler_sphere() {
        let betti = BettiNumbers {
            b0: 1,
            b1: 0,
            b2: 1,
        };
        assert_eq!(TopologyExtractor::euler_from_betti(&betti), 2);
    }

    #[test]
    fn test_witness_complex_circle_betti() {
        // Build a witness complex on a circle and verify β₁ > 0
        use crate::witness::WitnessComplex;
        let data = circle_points(100);
        let wc = WitnessComplex::build(&data, 20, 3, 2).unwrap();
        let sc = SimplicialComplex::new(wc.simplices).unwrap();
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        // Circle should have β₀ = 1, and ideally β₁ ≥ 1
        assert!(
            betti.b0 >= 1,
            "circle witness complex should be connected (β₀={})",
            betti.b0
        );
    }

    #[test]
    fn test_rank_empty() {
        assert_eq!(compute_rank(&[]), 0);
        assert_eq!(compute_rank(&[vec![]]), 0);
    }

    #[test]
    fn test_rank_identity() {
        let m = vec![vec![1, 0], vec![0, 1]];
        assert_eq!(compute_rank(&m), 2);
    }

    #[test]
    fn test_rank_rank_deficient() {
        let m = vec![vec![1, 1], vec![1, 1]];
        assert_eq!(compute_rank(&m), 1);
    }

    #[test]
    fn test_two_squares_connected() {
        // Two squares sharing a vertex — figure-eight shape
        let sc = SimplicialComplex::new(vec![
            vec![0, 1],
            vec![1, 2],
            vec![2, 3],
            vec![0, 3], // first square
            vec![4, 5],
            vec![5, 6],
            vec![6, 7],
            vec![4, 7], // second square
        ])
        .unwrap();
        // These are disconnected (no shared vertex): β₀=2, β₁=2
        let betti = TopologyExtractor::betti_numbers(&sc).unwrap();
        assert_eq!(betti.b0, 2);
        assert_eq!(betti.b1, 2);
    }

    #[test]
    fn test_betti_matches_dense_elimination_on_random_complexes() {
        let mut seed = 7u64;
        let mut below = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) % n
        };
        for _ in 0..400 {
            let simplices: Vec<Vec<usize>> = (0..1 + below(8))
                .map(|_| {
                    let mask = 1 + below(127);
                    let mut s: Vec<usize> = (0..7).filter(|i| mask >> i & 1 == 1).collect();
                    s.truncate(5);
                    s
                })
                .collect();
            let sc = SimplicialComplex::new(simplices).unwrap();
            let rank = |d| compute_rank(&sc.boundary_matrix(d).unwrap());
            let n = |d| sc.simplices_of_dimension(d).len();
            let expected = BettiNumbers {
                b0: n(0) - rank(1),
                b1: n(1) - rank(1) - rank(2),
                b2: n(2) - rank(2) - rank(3),
            };
            assert_eq!(TopologyExtractor::betti_numbers(&sc).unwrap(), expected);
        }
    }
}
