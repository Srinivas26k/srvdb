//! Filtered search example: add vectors with metadata, then search only
//! the records whose metadata matches a filter.
//!
//! Run with `cargo run -p srvdb --example filtered_search`.

use anyhow::Result;
use srvdb::types::DatabaseConfig;
use srvdb::{Filter, SrvDB, Vector, VectorEngine};

/// Smallest dimension SrvDB accepts
const DIM: usize = 128;

/// Pads four readable values with zeros up to `DIM`
fn vector(head: [f32; 4]) -> Vector {
    let mut values = vec![0.0; DIM];
    values[..4].copy_from_slice(&head);
    Vector::new(values)
}

fn print_results(results: &[srvdb::SearchResult]) {
    for (i, r) in results.iter().enumerate() {
        let meta = r.metadata.as_deref().unwrap_or("none");
        println!("  {}. id {} | score {:.4} | {}", i + 1, r.id, r.score, meta);
    }
}

fn main() -> Result<()> {
    println!(
        "SrvDB {} filtered search example\n",
        env!("CARGO_PKG_VERSION")
    );

    // A temporary directory, removed when the example ends
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("filtered_db");
    let path = path.to_str().expect("temp path is UTF-8");
    let mut db = SrvDB::new_with_config(path, DatabaseConfig::new(DIM)?)?;

    // Only the first four values differ, to keep the example readable
    let docs = [
        (
            [0.9, 0.1, 0.0, 0.0],
            r#"{"title": "Rust Programming", "category": "tech", "year": 2021}"#,
        ),
        (
            [0.1, 0.9, 0.0, 0.0],
            r#"{"title": "Machine Learning", "category": "science", "year": 2023}"#,
        ),
        (
            [0.8, 0.2, 0.1, 0.0],
            r#"{"title": "Web Development", "category": "tech", "year": 2019}"#,
        ),
        (
            [0.2, 0.8, 0.1, 0.0],
            r#"{"title": "Data Analysis", "category": "science", "year": 2020}"#,
        ),
        (
            [0.7, 0.0, 0.3, 0.0],
            r#"{"title": "Database Design", "category": "tech", "year": 2024}"#,
        ),
    ];
    for (values, meta) in docs {
        db.add(&vector(values), meta)?;
    }
    db.persist()?;
    println!("Added {} documents\n", docs.len());

    let query = vector([0.85, 0.15, 0.05, 0.0]);

    println!("Top 3 with no filter:");
    print_results(&db.search(&query, 3)?);

    // Equality on one field
    let science = Filter::from_json(r#"{"category": "science"}"#)?;
    println!("\nTop 3 where category is \"science\":");
    print_results(&db.search_where(&query, 3, &science)?);

    // Operators combine: tech documents from 2020 onwards
    let recent_tech = Filter::from_json(r#"{"category": "tech", "year": {"$gte": 2020}}"#)?;
    println!("\nTop 3 tech documents from 2020 onwards:");
    print_results(&db.search_where(&query, 3, &recent_tech)?);

    // A filter that matches nothing returns no results, not an error
    let none = Filter::from_json(r#"{"category": "history"}"#)?;
    let empty = db.search_where(&query, 3, &none)?;
    println!("\nResults for category \"history\": {}", empty.len());

    Ok(())
}
