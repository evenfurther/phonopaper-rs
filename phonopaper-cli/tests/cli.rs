use std::{fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn encode_and_decode_audio_via_png() {
    let path = std::env::temp_dir().join(format!("phonopaper-cli-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let scratch = Scratch(path);
    let png = scratch.0.join("code.png");
    let wav = scratch.0.join("decoded.wav");
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../phonopaper-rs/tests/fixtures/sine_440hz.mp3");
    let binary = env!("CARGO_BIN_EXE_phonopaper");

    let encode = Command::new(binary)
        .arg("encode")
        .arg(source)
        .arg(&png)
        .output()
        .unwrap();
    assert!(
        encode.status.success(),
        "{}",
        String::from_utf8_lossy(&encode.stderr)
    );
    assert!(fs::read(&png).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));

    let decode = Command::new(binary)
        .arg("decode")
        .arg(&png)
        .arg(&wav)
        .output()
        .unwrap();
    assert!(
        decode.status.success(),
        "{}",
        String::from_utf8_lossy(&decode.stderr)
    );
    let bytes = fs::read(&wav).unwrap();
    assert!(bytes.len() > 44);
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
}

#[test]
fn decode_rejects_missing_input() {
    let output = Command::new(env!("CARGO_BIN_EXE_phonopaper"))
        .args(["decode", "missing-input.png", "unused.wav"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("decode failed"));
}
