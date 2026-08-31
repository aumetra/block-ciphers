use crate::consts::SIGMAS;

// -- Affine transformation matrices --
// See: <https://arxiv.org/pdf/2411.12360>

#[rustfmt::skip]
const L1: [u8; 8] = [
    0b10111100,
    0b11000000,
    0b01011100,
    0b10100110,
    0b10001010,
    0b00010000,
    0b00111000,
    0b11111111,
];
const C1: u8 = 0b00001000;

// Computed from the paper via Sage:
//
// ```sage
// L2 = Matrix(GF(2), [
//     [1,1,1,1,1,0,0,0],
//     [0,1,1,0,1,0,0,0],
//     [1,1,1,0,0,0,0,1],
//     [1,1,1,1,0,1,1,1],
//     [1,0,1,0,0,0,0,1],
//     [1,1,1,0,0,1,1,0],
//     [1,1,1,0,0,0,1,0],
//     [1,1,1,0,0,1,0,0],
// ])
//
// L2.inverse()
// ```
#[rustfmt::skip]
const L2_INV: [u8; 8] = [
    0b11110011,
    0b00101000,
    0b11011100,
    0b00110011,
    0b10110100,
    0b00000110,
    0b00000101,
    0b00100111,
];
const C2: u8 = 0b10101000;

extern crate std;
// -- End affine transformation matrices --

static AFFINE_GFNI: std::sync::OnceLock<Option<GfniPackFn>> = std::sync::OnceLock::new();
static L1_PACKED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
static L2_INV_PACKED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

type GfniPackFn = fn(&[u8; 8]) -> u64;

fn pack_reversed(l: &[u8; 8]) -> u64 {
    let mut bytes = [0u8; 8];
    for k in 0..8 {
        bytes[k] = l[7 - k];
    }
    u64::from_le_bytes(bytes)
}

fn pack_direct(l: &[u8; 8]) -> u64 {
    u64::from_le_bytes(*l)
}

fn scalar_affine_x8(inputs: [u8; 8], l: &[u8; 8], c: u8) -> [u8; 8] {
    inputs.map(|x| {
        let mut y = 0u8;
        for (i, row) in l.iter().enumerate() {
            let bit = (row & x).count_ones() & 1;
            y |= (bit as u8) << (7 - i);
        }
        y ^ c
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "gfni")]
#[allow(unsafe_code)]
unsafe fn gfni_affine_x8_raw(inputs: [u8; 8], matrix_u64: u64) -> [u8; 8] {
    let x = core::arch::x86_64::_mm_set_epi64x(0, i64::from_le_bytes(inputs));
    let a = core::arch::x86_64::_mm_set_epi64x(0, matrix_u64 as i64);
    let result = core::arch::x86_64::_mm_gf2p8affine_epi64_epi8::<0>(x, a);
    let low: i64 = core::arch::x86_64::_mm_cvtsi128_si64(result);
    low.to_le_bytes()
}

/// Detects and caches (once, process-wide) which GFNI byte-packing
/// convention matches the existing scalar reference, if GFNI is available
/// at all. Returns None on non-x86_64, no GFNI, or if neither convention
/// matched — callers must fall back to scalar in that case.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
fn gfni_pack_fn() -> Option<GfniPackFn> {
    *AFFINE_GFNI.get_or_init(|| {
        if !std::is_x86_feature_detected!("gfni") {
            return None;
        }
        let probe: [u8; 8] = [0x00, 0x01, 0x02, 0x03, 0xAB, 0xCD, 0xEF, 0xFF];
        let l_probe = &[
            0b1011_0110u8,
            0b0110_1001,
            0b1111_0000,
            0b0000_1111,
            0b1010_1010,
            0b0101_0101,
            0b1100_0011,
            0b0011_1100,
        ];
        let expected = scalar_affine_x8(probe, l_probe, 0);

        for pack in [pack_reversed as GfniPackFn, pack_direct as GfniPackFn] {
            let matrix_u64 = pack(l_probe);
            let got = unsafe { gfni_affine_x8_raw(probe, matrix_u64) };
            if got == expected {
                return Some(pack);
            }
        }
        None
    })
}

/// Batched GF(2) affine transform over 8 bytes at once, using a
/// PRE-PACKED matrix constant (computed once, not per call).
#[allow(unsafe_code)]
fn gf2_affine_x8_packed(inputs: [u8; 8], packed_matrix_u64: u64, c: u8) -> [u8; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if gfni_pack_fn().is_some() {
            let raw = unsafe { gfni_affine_x8_raw(inputs, packed_matrix_u64) };
            return raw.map(|b| b ^ c);
        }
    }
    // scalar fallback path never uses packed_matrix_u64 — it needs the raw
    // matrix, handled by callers via scalar_affine_x8 directly (see sbox_x8)
    unreachable!("gf2_affine_x8_packed called without a valid GFNI path or fallback wiring")
}

/// Get L1's pre-packed matrix, computing it exactly once.
fn l1_packed() -> u64 {
    *L1_PACKED.get_or_init(|| {
        let pack_fn = gfni_pack_fn().unwrap_or(pack_direct);
        pack_fn(&L1)
    })
}

/// Get L2_INV's pre-packed matrix, computing it exactly once.
fn l2_inv_packed() -> u64 {
    *L2_INV_PACKED.get_or_init(|| {
        let pack_fn = gfni_pack_fn().unwrap_or(pack_direct);
        pack_fn(&L2_INV)
    })
}

fn gf2_affine_x8(inputs: [u8; 8], l: &[u8; 8], packed: u64, c: u8) -> [u8; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        if gfni_pack_fn().is_some() {
            return gf2_affine_x8_packed(inputs, packed, c);
        }
    }
    scalar_affine_x8(inputs, l, c)
}

/// Affine transform over GF(2)
fn gf2_affine(x: u8, l: &[u8; 8], c: u8) -> u8 {
    let mut y = 0;
    for (i, l) in l.iter().enumerate() {
        let bit = (l & x).count_ones() & 1;
        y |= (bit as u8) << (7 - i);
    }
    y ^ c
}

/// Standalone SubBytes function, getting rid of AddRoundKey and MixColumns + ShiftRows
fn aes_subbytes(input: u8) -> u8 {
    let mut block = aes::Block::default();
    block[0] = input;

    aes::hazmat::cipher_round(&mut block, &Default::default());
    aes::hazmat::inv_mix_columns(&mut block);

    block[0]
}

fn sbox0(x: u8) -> u8 {
    let x = gf2_affine(x, &L1, C1);
    let y = aes_subbytes(x);
    gf2_affine(y ^ C2, &L2_INV, 0)
}

fn sbox1(x: u8) -> u8 {
    sbox0(x).rotate_left(1)
}

fn sbox2(x: u8) -> u8 {
    sbox0(x).rotate_right(1)
}

fn sbox3(x: u8) -> u8 {
    sbox0(x.rotate_left(1))
}

// Derivation Sage code:
//
// ```
// # ShiftRows permutation, derived from S'[r][c] = S[r][(c+r) mod 4]
// # (column-major state, flat index = row + 4*col)
// PERM = [0] * 16
// for r in range(4):
//     for c in range(4):
//         PERM[r + 4 * c] = r + 4 * ((c + r) % 4)
//
// # inverse permutation, to undo ShiftRows
// INV = [0] * 16
// for i, p in enumerate(PERM):
//     INV[p] = i
// ```
const INV_SHIFT_ROWS: [usize; 16] = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3];

fn aes_subbytes_x8(inputs: [u8; 8]) -> [u8; 8] {
    let mut block = aes::Block::default();
    block[0..8].copy_from_slice(&inputs);

    aes::hazmat::cipher_round(&mut block, &aes::Block::default()); // SubBytes -> ShiftRows -> MixColumns -> (+0)
    aes::hazmat::inv_mix_columns(&mut block);

    let mut out = [0u8; 8];
    for j in 0..8 {
        out[j] = block[INV_SHIFT_ROWS[j]];
    }
    out
}

fn sbox_x8(input: u64, key: u64) -> [u8; 8] {
    let mut x = (input ^ key).to_be_bytes();
    x[3] = x[3].rotate_left(1);
    x[6] = x[6].rotate_left(1);

    let x1 = gf2_affine_x8(x, &L1, l1_packed(), C1);
    let y = aes_subbytes_x8(x1);
    let s = gf2_affine_x8(y.map(|b| b ^ C2), &L2_INV, l2_inv_packed(), 0);

    [
        s[0],
        s[1].rotate_left(1),
        s[2].rotate_right(1),
        s[3],
        s[4].rotate_left(1),
        s[5].rotate_right(1),
        s[6],
        s[7],
    ]
}

/// F-function of component of Camellia defined in RFC 3713.
/* pub(crate) fn f(input: u64, key: u64) -> u64 {
    let x = (input ^ key).to_be_bytes();

    let z1 = 0x0101_0100_0100_0001 * u64::from(sbox0(x[0]));
    let z2 = 0x0001_0101_0101_0000 * u64::from(sbox1(x[1]));
    let z3 = 0x0100_0101_0001_0100 * u64::from(sbox2(x[2]));
    let z4 = 0x0101_0001_0000_0101 * u64::from(sbox3(x[3]));
    let z5 = 0x0001_0101_0001_0101 * u64::from(sbox1(x[4]));
    let z6 = 0x0100_0101_0100_0101 * u64::from(sbox2(x[5]));
    let z7 = 0x0101_0001_0101_0001 * u64::from(sbox3(x[6]));
    let z8 = 0x0101_0100_0101_0100 * u64::from(sbox0(x[7]));

    z1 ^ z2 ^ z3 ^ z4 ^ z5 ^ z6 ^ z7 ^ z8
} */

pub(crate) fn f(input: u64, key: u64) -> u64 {
    let s = sbox_x8(input, key);

    let z1 = 0x0101_0100_0100_0001 * u64::from(s[0]);
    let z2 = 0x0001_0101_0101_0000 * u64::from(s[1]);
    let z3 = 0x0100_0101_0001_0100 * u64::from(s[2]);
    let z4 = 0x0101_0001_0000_0101 * u64::from(s[3]);
    let z5 = 0x0001_0101_0001_0101 * u64::from(s[4]);
    let z6 = 0x0100_0101_0100_0101 * u64::from(s[5]);
    let z7 = 0x0101_0001_0101_0001 * u64::from(s[6]);
    let z8 = 0x0101_0100_0101_0100 * u64::from(s[7]);

    z1 ^ z2 ^ z3 ^ z4 ^ z5 ^ z6 ^ z7 ^ z8
}

/// FL-function of component of Camellia defined in RFC 3713.
pub(crate) fn fl(input: u64, key: u64) -> u64 {
    let mut x1 = u32::try_from(input >> 32).unwrap();
    let mut x2 = u32::try_from(input & 0xffff_ffff).unwrap();

    let k1 = u32::try_from(key >> 32).unwrap();
    let k2 = u32::try_from(key & 0xffff_ffff).unwrap();

    x2 ^= (x1 & k1).rotate_left(1);
    x1 ^= x2 | k2;

    (u64::from(x1) << 32) | u64::from(x2)
}

/// FLINV-function of component of Camellia defined in RFC 3713.
pub(crate) fn flinv(input: u64, key: u64) -> u64 {
    let mut y1 = u32::try_from(input >> 32).unwrap();
    let mut y2 = u32::try_from(input & 0xffff_ffff).unwrap();

    let k1 = u32::try_from(key >> 32).unwrap();
    let k2 = u32::try_from(key & 0xffff_ffff).unwrap();

    y1 ^= y2 | k2;
    y2 ^= (y1 & k1).rotate_left(1);

    (u64::from(y1) << 32) | u64::from(y2)
}

pub(crate) fn set_ka(kl: (u64, u64), kr: (u64, u64)) -> (u64, u64) {
    let mut d1 = kl.0 ^ kr.0;
    let mut d2 = kl.1 ^ kr.1;
    d2 ^= f(d1, SIGMAS[0]);
    d1 ^= f(d2, SIGMAS[1]);
    d1 ^= kl.0;
    d2 ^= kl.1;
    d2 ^= f(d1, SIGMAS[2]);
    d1 ^= f(d2, SIGMAS[3]);

    (d1, d2)
}

pub(crate) fn set_kb(ka: (u64, u64), kr: (u64, u64)) -> (u64, u64) {
    let mut d1 = ka.0 ^ kr.0;
    let mut d2 = ka.1 ^ kr.1;
    d2 ^= f(d1, SIGMAS[4]);
    d1 ^= f(d2, SIGMAS[5]);

    (d1, d2)
}

/// Performs rotate left and taking the higher-half of it.
fn rotate_left_high(val: (u64, u64), mut shift: u8) -> u64 {
    if shift >= 64 {
        shift -= 64;
    }

    (val.0 << shift) | (val.1 >> (64 - shift))
}

/// Performs rotate left and taking the lower-half of it.
fn rotate_left_low(val: (u64, u64), mut shift: u8) -> u64 {
    if shift >= 64 {
        shift -= 64;
    }

    (val.0 >> (64 - shift)) | (val.1 << shift)
}

pub(crate) fn gen_subkeys26(kl: (u64, u64), ka: (u64, u64)) -> [u64; 26] {
    let mut k = [0; 26];

    k[0] = kl.0;
    k[1] = kl.1;

    k[2] = ka.0;
    k[3] = ka.1;
    k[4] = rotate_left_high(kl, 15);
    k[5] = rotate_left_low(kl, 15);
    k[6] = rotate_left_high(ka, 15);
    k[7] = rotate_left_low(ka, 15);

    k[8] = rotate_left_high(ka, 30);
    k[9] = rotate_left_low(ka, 30);

    k[10] = rotate_left_high(kl, 45);
    k[11] = rotate_left_low(kl, 45);
    k[12] = rotate_left_high(ka, 45);
    k[13] = rotate_left_low(kl, 60);
    k[14] = rotate_left_high(ka, 60);
    k[15] = rotate_left_low(ka, 60);

    k[16] = rotate_left_low(kl, 77);
    k[17] = rotate_left_high(kl, 77);

    k[18] = rotate_left_low(kl, 94);
    k[19] = rotate_left_high(kl, 94);
    k[20] = rotate_left_low(ka, 94);
    k[21] = rotate_left_high(ka, 94);
    k[22] = rotate_left_low(kl, 111);
    k[23] = rotate_left_high(kl, 111);

    k[24] = rotate_left_low(ka, 111);
    k[25] = rotate_left_high(ka, 111);

    k
}

pub(crate) fn get_subkeys34(
    kl: (u64, u64),
    kr: (u64, u64),
    ka: (u64, u64),
    kb: (u64, u64),
) -> [u64; 34] {
    let mut k = [u64::default(); 34];

    k[0] = kl.0;
    k[1] = kl.1;

    k[2] = kb.0;
    k[3] = kb.1;
    k[4] = rotate_left_high(kr, 15);
    k[5] = rotate_left_low(kr, 15);
    k[6] = rotate_left_high(ka, 15);
    k[7] = rotate_left_low(ka, 15);

    k[8] = rotate_left_high(kr, 30);
    k[9] = rotate_left_low(kr, 30);

    k[10] = rotate_left_high(kb, 30);
    k[11] = rotate_left_low(kb, 30);
    k[12] = rotate_left_high(kl, 45);
    k[13] = rotate_left_low(kl, 45);
    k[14] = rotate_left_high(ka, 45);
    k[15] = rotate_left_low(ka, 45);

    k[16] = rotate_left_high(kl, 60);
    k[17] = rotate_left_low(kl, 60);

    k[18] = rotate_left_high(kr, 60);
    k[19] = rotate_left_low(kr, 60);
    k[20] = rotate_left_high(kb, 60);
    k[21] = rotate_left_low(kb, 60);
    k[22] = rotate_left_low(kl, 77);
    k[23] = rotate_left_high(kl, 77);

    k[24] = rotate_left_low(ka, 77);
    k[25] = rotate_left_high(ka, 77);

    k[26] = rotate_left_low(kr, 94);
    k[27] = rotate_left_high(kr, 94);
    k[28] = rotate_left_low(ka, 94);
    k[29] = rotate_left_high(ka, 94);
    k[30] = rotate_left_low(kl, 111);
    k[31] = rotate_left_high(kl, 111);

    k[32] = rotate_left_low(kb, 111);
    k[33] = rotate_left_high(kb, 111);

    k
}
