use std::{fs, io, path::Path};
use tule_rust::{gguf, inkling::Model};

#[test]
fn rejects_nonfinite_router_weights_before_selecting_a_backend() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/native-decoders/inkling2-serving.gguf");
    let mut contents = fs::read(fixture).unwrap();
    let catalog = gguf::read(io::Cursor::new(&contents)).unwrap();
    let name = "blk.0.ffn_gate_inp.weight";
    let matrix = catalog.tensors.iter().find(|t| t.name == name).unwrap();
    assert_eq!(matrix.kind, 0);
    // Use the last expert so validation must inspect beyond the first row.
    let last_expert = matrix.dimensions[1] - 1;
    let offset = (catalog.data_offset + matrix.offset + 4 * matrix.dimensions[0] * last_expert) as usize;
    let path = std::env::temp_dir().join(format!("inkling-router-{}.gguf", uuid::Uuid::new_v4()));
    for invalid in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        contents[offset..offset + 4].copy_from_slice(&invalid.to_le_bytes());
        fs::write(&path, &contents).unwrap();
        let error = Model::load(&path).err();
        fs::remove_file(&path).unwrap();
        let err = error.expect("corrupt router was accepted");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains(&format!("{name} in expert row {last_expert}")));
    }
}
