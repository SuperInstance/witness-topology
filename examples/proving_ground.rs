use witness_topology::{SimplicialComplex, TopologyExtractor, WitnessComplex};
fn main() -> Result<(), witness_topology::TopologyError> {
    let data: Vec<Vec<f64>> = (0..100)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / 100.0;
            vec![a.cos(), a.sin()]
        })
        .collect();
    let complex = WitnessComplex::build(&data, 20, 3, 2)?;
    let n_simplices = complex.simplices.len();
    let shape = SimplicialComplex::new(complex.simplices)?;
    let betti = TopologyExtractor::betti_numbers(&shape)?;
    let checksum = (betti.b0 as i64) * 100000 + (betti.b1 as i64) * 1000 + n_simplices as i64;
    println!(
        "PROVING witness-topology b0={} b1={} simplices={} checksum={}",
        betti.b0, betti.b1, n_simplices, checksum
    );
    assert_eq!((betti.b0, betti.b1), (1, 1));
    Ok(())
}
