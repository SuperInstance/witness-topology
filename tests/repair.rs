use std::time::Instant;
use witness_topology::*;

#[test]
fn nerve_matches_brute_force() {
    let mut seed = 3u64;
    let mut below = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) % n
    };
    for _ in 0..300 {
        let covers: Vec<Vec<usize>> = (0..1 + below(7))
            .map(|_| (0..1 + below(4)).map(|_| below(6) as usize).collect())
            .collect();
        let nerve = NerveConstruction::from_covers(covers.clone()).unwrap();
        // Every subset of covers with a common point, by trying them all.
        let mut expected = Vec::new();
        for mask in 1u32..1 << covers.len() {
            let set: Vec<usize> = (0..covers.len()).filter(|i| mask >> i & 1 == 1).collect();
            let meets = (0..6).any(|p| set.iter().all(|&i| covers[i].contains(&p)));
            if set.len() == 1 || meets {
                expected.push(set);
            }
        }
        expected.sort();
        assert_eq!(nerve.nerve.simplices, expected, "{covers:?}");
    }
}

#[test]
fn large_simplex_is_quick_and_huge_is_refused() {
    let start = Instant::now();
    let sc = SimplicialComplex::new(vec![(0..12).collect()]).unwrap();
    assert_eq!(sc.simplices.len(), 4095);
    assert!(start.elapsed().as_secs() < 2);
    assert!(SimplicialComplex::new(vec![(0..60).collect()]).is_err());
    assert!(SimplicialComplex::new(vec![vec![]]).is_err());
    assert!(SimplicialComplex::new(vec![vec![1, 1]]).is_err());
}

#[test]
fn bad_points_are_errors() {
    let data = vec![vec![0.0], vec![f64::NAN], vec![1.0]];
    assert!(WitnessComplex::build(&data, 2, 2, 1).is_err());
    assert!(WitnessComplex::build_with_landmarks(&[vec![0.0]], &[vec![0.0, 5.0]], 1, 1).is_err());
    assert!(NerveConstruction::from_ball_cover(&[vec![0.0]], f64::NAN).is_err());
    assert!(NerveConstruction::from_covers(vec![vec![]]).is_err());
}

#[test]
fn extreme_parameters_do_not_panic() {
    let data = vec![vec![0.0], vec![1.0]];
    let c = WitnessComplex::build(&data, 2, usize::MAX, usize::MAX).unwrap();
    assert_eq!(c.simplices.len(), 3);
    let many: Vec<Vec<f64>> = (0..60).map(|i| vec![i as f64]).collect();
    assert!(WitnessComplex::build(&many, 60, 60, 59).is_err());
}

#[test]
fn a_complex_missing_faces_has_no_betti_numbers() {
    let mut sc = SimplicialComplex::new(vec![vec![0, 1, 2]]).unwrap();
    sc.simplices.retain(|s| s != &[0, 1]);
    assert!(TopologyExtractor::betti_numbers(&sc).is_err());
}
