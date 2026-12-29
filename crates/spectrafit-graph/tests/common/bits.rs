//! Digests of floating-point results, for the proof that a rebuild changed no bit.
//!
//! A digest covers every value, so a fixture stays small however long the curve
//! is. It says that something moved and not by how much; tests that use it keep a
//! few plain values next to it for hosts with another processor.

/// FNV-1a over the bit patterns of `values`, as 16 hexadecimal digits. Every NaN
/// counts as the same value: its sign and payload are not defined by the arithmetic.
pub(crate) fn digest(values: impl IntoIterator<Item = f64>) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        let bits = if value.is_nan() { f64::NAN } else { value }.to_bits();
        for byte in bits.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}
