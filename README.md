# witness-topology

## Install

```sh
cargo add witness-topology
```

Or in `Cargo.toml`:

```toml
[dependencies]
witness-topology = "0.2.1"
```

Docs: https://docs.rs/witness-topology · crates.io: https://crates.io/crates/witness-topology

[![crates.io](https://img.shields.io/crates/v/witness-topology.svg)](https://crates.io/crates/witness-topology)
[![docs.rs](https://docs.rs/witness-topology/badge.svg)](https://docs.rs/witness-topology)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## The Problem

You have a point cloud (agent states, sensor readings, word embeddings) and you want to know its shape: how many connected components? Any loops? Any voids?

The Vietoris-Rips complex is the standard tool: connect all points within distance ε. It grows very fast with the number of points.

## The Idea: Landmarks and Witnesses

Pick a few **landmark points**. Let every data point, a **witness**, vote on which landmarks belong together. Here a witness joins its `k` nearest landmarks into a simplex.

This is inspired by the witness complex of de Silva and Carlsson (2004), but it is a simpler rule than theirs. No theorem here says the result has the shape of your data. Try more than one choice of landmarks and `k`.

### The analogy

Imagine mapping a city by asking tourists "which landmarks are closest to you?" If a tourist names A and B, then A and B are probably close.

## Install

```toml
[dependencies]
witness-topology = "0.2"
```

Version 0.2.0 may not be published yet: see crates.io.

## How It Works

```rust
use witness_topology::{SimplicialComplex, TopologyExtractor, WitnessComplex};

// 100 points on a circle
let data: Vec<Vec<f64>> = (0..100)
    .map(|i| {
        let a = std::f64::consts::TAU * i as f64 / 100.0;
        vec![a.cos(), a.sin()]
    })
    .collect();

// 20 landmarks (farthest-point sampling), 3 nearest, up to triangles
let complex = WitnessComplex::build(&data, 20, 3, 2)?;
let shape = SimplicialComplex::new(complex.simplices)?;
let betti = TopologyExtractor::betti_numbers(&shape)?;

assert_eq!((betti.b0, betti.b1), (1, 1)); // one piece, one loop
# Ok::<(), witness_topology::TopologyError>(())
```

Three selection strategies:

- **Random**: uniform, from a fixed seed
- **MaxMin** (used by `build`): each landmark is the point farthest from those already picked
- **Density**: random, weighted toward dense regions

### Nerve of a cover

The **nerve** of a cover has one vertex per cover, and a simplex for each set of covers that share a point.

```rust
use witness_topology::NerveConstruction;

let data: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64]).collect();
let nerve = NerveConstruction::from_ball_cover(&data, 1.5)?;
assert_eq!(nerve.covers.len(), 10);
# Ok::<(), witness_topology::TopologyError>(())
```

A ball here holds data points only. Two balls that overlap in space but share no data point are not joined.

## Limits

Too large an input is an error.

- A simplex has at most 17 vertices, so a point can lie in at most 17 covers.
- A complex has at most 200,000 simplices.
- Ball covers and density sampling take at most 5,000 points.

## Module Map

| Module | What it does |
|---|---|
| `landmark` | `LandmarkSelector`: random, maxmin, density-weighted selection |
| `witness` | `WitnessComplex`: build from landmarks and witnesses |
| `complex` | `SimplicialComplex`: face closure, boundary matrices, Euler characteristic |
| `topology` | `TopologyExtractor`: β₀, β₁, β₂ mod 2 |
| `nerve` | `NerveConstruction`: nerve of a cover, ball-cover builder |
| `error` | `TopologyError` |

## Links

- [Documentation](https://docs.rs/witness-topology)
- [Repository](https://github.com/SuperInstance/witness-topology)
- [crates.io](https://crates.io/crates/witness-topology)
- de Silva & Carlsson (2004), *Topological estimation using witness complexes*

## Related crates

- [topo-merge](https://crates.io/crates/topo-merge) — Topological merging of agent belief states — persistent homology for multi-agent consensus
- [difftop-rs](https://crates.io/crates/difftop-rs) — Differential topology in Rust — smooth manifolds, tangent bundles, differential forms, Stokes' theorem, degree theory

## License

MIT
