//! The wells of a plate.
//!
//! `docs/wire.md` says which of them is opened. The rules are those of the server
//! (`lens_plate.go`). It knows from the list of an upload what a well holds. Here its folders say so.

use serde_json::Value;

use crate::{document::inside, folder::Folder};

/// A well that holds a picture.
#[derive(Debug)]
pub(crate) struct Well {
    /// The names of its row and its column: `A/3`.
    pub(crate) path: String,
    /// The numbers of its row and its column, from 0 on.
    place: (usize, usize),
}

/// The wells of a plate that hold a picture, row by row. The indexes of a well are not read: its
/// path names its row and its column, and before version 0.4 there is nothing else.
pub(crate) fn wells(folder: &Folder, plate: &Value) -> Vec<Well> {
    let listed = plate["wells"].as_array().into_iter().flatten();
    let paths = listed.filter_map(|well| inside(well["path"].as_str()?.trim()).ok());
    let mut names = Vec::new();
    for path in paths {
        let parts = path.split_once('/').filter(|(_, column)| !column.contains('/'));
        names.extend(parts.map(|(row, column)| (row.to_owned(), column.to_owned())));
    }
    let rows = edge(&plate["rows"], names.iter().map(|(row, _)| row));
    let columns = edge(&plate["columns"], names.iter().map(|(_, column)| column));
    let number =
        |edge: &[String], name: &str| edge.iter().position(|one| one == name).unwrap_or_default();
    let held = names.iter().filter_map(|(row, column)| {
        let path = format!("{row}/{column}");
        let place = (number(&rows, row), number(&columns, column));
        folder.has_folders(&path).then_some(Well { path, place })
    });
    let mut wells: Vec<_> = held.collect();
    wells.sort_by_key(|well| well.place);
    wells.dedup_by_key(|well| well.place);
    wells
}

/// The names at an edge of a plate, each once, and those that only the path of a well has. Some
/// writers list them in the order in which they have met them. Names that say nothing about their
/// order keep that of the file.
fn edge<'a>(names: &Value, of_wells: impl Iterator<Item = &'a String>) -> Vec<String> {
    let names = names.as_array().into_iter().flatten().map(|one| match &one["name"] {
        Value::String(name) => name.trim().to_owned(),
        Value::Number(number) => number.to_string(),
        _ => String::new(),
    });
    let mut edge: Vec<String> = Vec::new();
    for name in names.chain(of_wells.cloned()) {
        if !name.is_empty() && !edge.contains(&name) {
            edge.push(name);
        }
    }
    if edge.iter().all(|name| is_plain(name)) {
        edge.sort_by(|a, b| (a.len(), a).cmp(&(b.len(), b)));
    }
    edge
}

/// Whether everybody puts such names in the same order: numbers, and A to Z and then AA.
fn is_plain(name: &str) -> bool {
    let has = |is_one: fn(&u8) -> bool| name.as_bytes().iter().all(is_one);
    has(u8::is_ascii_digit)
        || (name.len() <= 2 && (has(u8::is_ascii_uppercase) || has(u8::is_ascii_lowercase)))
}

/// The wells from the middle of all of them outwards. The edge of a plate is often empty.
pub(crate) fn from_middle(wells: &[Well]) -> Vec<&Well> {
    let rows: usize = wells.iter().map(|well| well.place.0).sum();
    let columns: usize = wells.iter().map(|well| well.place.1).sum();
    // The middle is a mean, so distances are counted in parts of a well.
    let count = wells.len();
    let distance = |well: &&Well| {
        let down = (count * well.place.0).abs_diff(rows);
        let right = (count * well.place.1).abs_diff(columns);
        down * down + right * right
    };
    let mut wells: Vec<_> = wells.iter().collect();
    wells.sort_by_key(distance);
    wells
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_edges_of_a_plate_are_in_the_order_of_everybody() {
        let edge_of = |names: Value| edge(&names, std::iter::empty()).join(" ");
        let named = |names: &[&str]| names.iter().map(|name| json!({ "name": name })).collect();
        assert_eq!(edge_of(named(&["B", "AA", "A", "B"])), "A B AA");
        assert_eq!(edge_of(json!([{ "name": 10 }, { "name": 2 }, {}])), "2 10");
        // Nobody knows which of them comes first.
        assert_eq!(edge_of(named(&["high", "low", "control"])), "high low control");
    }

    #[test]
    fn the_first_well_is_one_in_the_middle_of_those_that_hold_a_picture() {
        let well = |place: (usize, usize)| Well { path: format!("{}/{}", place.0, place.1), place };
        let plate: Vec<_> = (0..96).map(|number| well((number / 12, number % 12))).collect();
        let first: Vec<_> = from_middle(&plate).iter().take(4).map(|well| well.place).collect();
        assert_eq!(first, [(3, 5), (3, 6), (4, 5), (4, 6)]);
        assert!(from_middle(&[]).is_empty());
    }
}
