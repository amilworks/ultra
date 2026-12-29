//! Array metadata of Zarr 2 and Zarr 3, brought into one form.

use serde::Deserialize;
use serde_json::Value;

use crate::container::likely_block;

/// Why an array cannot be read. The text names the part of the metadata.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ArrayError {
    /// The metadata does not follow the specification.
    #[error("invalid array metadata: {0}")]
    Invalid(String),
    /// The metadata is fine, but this reader does not do that.
    #[error("{0} is not supported")]
    Unsupported(String),
}

fn invalid(what: impl Into<String>) -> ArrayError {
    ArrayError::Invalid(what.into())
}

fn unsupported(what: impl Into<String>) -> ArrayError {
    ArrayError::Unsupported(what.into())
}

/// The sample types a file can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DataType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F16,
    F32,
    F64,
}

impl DataType {
    pub(crate) const fn size(self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 | Self::F16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    pub(crate) const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    /// The code for "no data" as a sample has it. The rest of the engine knows no floats of 16
    /// bits and rounds to 32. No sample has a code that whole numbers cannot hold.
    pub(crate) fn no_data(self, code: f64) -> f64 {
        if self == Self::F16 { f16_value(f16_bits(code)) } else { code }
    }

    /// Its name in Zarr 3.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::I16 => "int16",
            Self::U16 => "uint16",
            Self::I32 => "int32",
            Self::U32 => "uint32",
            Self::I64 => "int64",
            Self::U64 => "uint64",
            Self::F16 => "float16",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    fn from_v3(name: &str) -> Option<Self> {
        let all = [
            Self::Bool,
            Self::I8,
            Self::U8,
            Self::I16,
            Self::U16,
            Self::I32,
            Self::U32,
            Self::I64,
            Self::U64,
            Self::F16,
            Self::F32,
            Self::F64,
        ];
        all.into_iter().find(|kind| kind.name() == name)
    }

    /// Reads a NumPy type string such as `<u2`. The flag is true for big-endian.
    fn from_v2(text: &str) -> Option<(Self, bool)> {
        let mut chars = text.chars();
        let big_endian = match chars.next()? {
            '<' | '|' => false,
            '>' => true,
            _ => return None,
        };
        let kind = match chars.as_str() {
            "b1" => Self::Bool,
            "i1" => Self::I8,
            "u1" => Self::U8,
            "i2" => Self::I16,
            "u2" => Self::U16,
            "i4" => Self::I32,
            "u4" => Self::U32,
            "i8" => Self::I64,
            "u8" => Self::U64,
            "f2" => Self::F16,
            "f4" => Self::F32,
            "f8" => Self::F64,
            _ => return None,
        };
        Some((kind, big_endian))
    }
}

/// One step between stored and plain bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Codec {
    /// A Blosc 1 container. It states itself how it was compressed.
    Blosc,
    Zstd,
    Gzip,
    Zlib,
    /// A block of LZ4 after its plain size as a 32-bit number, as `numcodecs` writes it.
    Lz4,
    /// Four bytes of checksum at the end.
    Crc32c,
}

impl Codec {
    /// The codec that Zarr and `numcodecs` call `name`. `setting` looks up a text among its
    /// settings.
    ///
    /// What cannot be decoded is refused here, when a file is opened. Otherwise every chunk
    /// would fail later, and nobody would know why.
    pub(crate) fn parse<'a>(
        name: &str,
        setting: impl Fn(&str) -> Option<&'a str>,
    ) -> Result<Self, ArrayError> {
        // Zarr 3 marks codecs that are not in its specification.
        Ok(match name.strip_prefix("numcodecs.").unwrap_or(name) {
            "blosc" => match setting("cname") {
                None | Some("blosclz" | "lz4" | "lz4hc" | "zlib" | "zstd") => Self::Blosc,
                Some(other) => return Err(unsupported(format!("Blosc with {other}"))),
            },
            "zstd" => Self::Zstd,
            "gzip" => Self::Gzip,
            "zlib" => Self::Zlib,
            "lz4" => Self::Lz4,
            "crc32c" => match setting("location") {
                None | Some("end") => Self::Crc32c,
                Some(other) => return Err(unsupported(format!("a checksum at the {other}"))),
            },
            _ => return Err(unsupported(format!("codec {name}"))),
        })
    }
}

/// What a stored object consists of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Division {
    /// One chunk.
    None,
    /// Chunks that the metadata describes.
    Shard(Shard),
    /// A Blosc container that is read in pieces with so many samples along each dimension. We
    /// decide that ourselves, see [`container`](crate::container).
    Container(Vec<u64>),
}

/// How the chunks inside one stored object are found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Shard {
    /// Samples per chunk along each dimension.
    pub(crate) chunk: Vec<u64>,
    /// Whether the index follows the chunks.
    pub(crate) index_at_end: bool,
    pub(crate) index_big_endian: bool,
    pub(crate) index_checksum: bool,
}

/// How a chunk's position becomes a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeyStyle {
    /// Keys start with `c`.
    prefix: bool,
    separator: char,
}

/// One array. Dimensions are in the order of `shape`, the slowest first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ArrayMeta {
    pub(crate) shape: Vec<u64>,
    /// What one stored object covers. Objects at the edge are stored in full.
    pub(crate) object: Vec<u64>,
    /// The parts of an object that can be read one by one.
    pub(crate) division: Division,
    pub(crate) data_type: DataType,
    /// The sample that stands for everything that was not stored, in the byte order of the
    /// stored chunks.
    pub(crate) fill: [u8; 8],
    /// The dimensions of a chunk in the order they are stored, the slowest first.
    pub(crate) order: Vec<usize>,
    pub(crate) big_endian: bool,
    /// The steps from stored to plain bytes, in the order in which they are undone.
    pub(crate) codecs: Vec<Codec>,
    /// If Blosc is the only step, and there are no shards, the plain bytes that its blocks
    /// probably have.
    pub(crate) block: Option<u64>,
    pub(crate) keys: KeyStyle,
    /// Names of the dimensions, if the array has them.
    pub(crate) names: Option<Vec<String>>,
}

impl ArrayMeta {
    const MAX_DIMENSIONS: usize = 8;
    /// The index of a larger shard would take more than 16 MiB.
    const MAX_CHUNKS_PER_OBJECT: u64 = 1 << 20;
    /// The bytes that the compressors of a chunk may make for each other. All but the last can
    /// make as much as the chunk has, of almost nothing. So this, and not the size of the file,
    /// limits how much memory and time they take. The slowest 8 MiB need two seconds in a
    /// browser on a fast computer.
    const MAX_BETWEEN: u64 = 8 << 20;

    /// Reads the content of `zarr.json` or `.zarray`.
    pub(crate) fn parse(json: &Value) -> Result<Self, ArrayError> {
        let mut meta = match json.get("zarr_format").and_then(Value::as_u64) {
            Some(3) => Self::parse_v3(json)?,
            Some(2) => Self::parse_v2(json)?,
            _ => return Err(invalid("no known zarr_format")),
        };
        meta.check()?;
        meta.check_codecs()?;
        if meta.big_endian
            && let Some(fill) = meta.fill.get_mut(..meta.data_type.size())
        {
            fill.reverse();
        }
        Ok(meta)
    }

    /// Samples per chunk along each dimension. A chunk is the least that can be decoded.
    pub(crate) fn chunk(&self) -> &[u64] {
        match &self.division {
            Division::None => &self.object,
            Division::Shard(shard) => &shard.chunk,
            Division::Container(piece) => piece,
        }
    }

    /// Plain size of a chunk in bytes.
    pub(crate) fn chunk_bytes(&self) -> u64 {
        self.bytes(self.chunk())
    }

    /// Plain size of all chunks in a stored object.
    pub(crate) fn object_bytes(&self) -> u64 {
        self.bytes(&self.object)
    }

    fn bytes(&self, samples: &[u64]) -> u64 {
        samples.iter().product::<u64>().saturating_mul(self.data_type.size() as u64)
    }

    /// The path of a stored object below the array.
    pub(crate) fn key(&self, index: &[u64]) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(index.len() + 1);
        if self.keys.prefix {
            parts.push("c".to_owned());
        }
        parts.extend(index.iter().map(u64::to_string));
        if parts.is_empty() {
            parts.push("0".to_owned());
        }
        parts.join(self.keys.separator.encode_utf8(&mut [0; 4]))
    }

    fn check(&self) -> Result<(), ArrayError> {
        let n = self.shape.len();
        if n > Self::MAX_DIMENSIONS {
            return Err(unsupported(format!("an array with {n} dimensions")));
        }
        if self.object.len() != n || self.chunk().len() != n {
            return Err(invalid("chunk shape and shape differ in length"));
        }
        if self.object.contains(&0) || self.chunk().contains(&0) {
            return Err(invalid("a chunk has no samples"));
        }
        if self.object.iter().zip(self.chunk()).any(|(object, chunk)| object % chunk != 0) {
            return Err(invalid("a shard does not hold a whole number of chunks"));
        }
        let product = |sizes: &[u64]| sizes.iter().try_fold(8_u64, |a, &b| a.checked_mul(b));
        if product(&self.shape).is_none() || product(&self.object).is_none() {
            return Err(invalid("the array is too large to address"));
        }
        let chunks: u64 = self.object.iter().zip(self.chunk()).map(|(o, c)| o / c).product();
        if chunks > Self::MAX_CHUNKS_PER_OBJECT {
            return Err(unsupported(format!("a shard of {chunks} chunks")));
        }
        let mut order = self.order.clone();
        order.sort_unstable();
        if order != (0..n).collect::<Vec<_>>() {
            return Err(invalid("transpose does not name every dimension once"));
        }
        if self.names.as_ref().is_some_and(|names| names.len() != n) {
            return Err(invalid("dimension names and shape differ in length"));
        }
        Ok(())
    }

    fn check_codecs(&self) -> Result<(), ArrayError> {
        let compressors = self.codecs.iter().filter(|&&codec| codec != Codec::Crc32c).count();
        let size = self.chunk_bytes();
        if size.saturating_mul(compressors.saturating_sub(1) as u64) > Self::MAX_BETWEEN {
            let size = size >> 20;
            return Err(unsupported(format!(
                "a chunk of {size} MB that is compressed {compressors} times"
            )));
        }
        Ok(())
    }

    fn parse_v3(json: &Value) -> Result<Self, ArrayError> {
        let raw: V3 = serde_json::from_value(json.clone()).map_err(|e| invalid(e.to_string()))?;
        if raw.node_type != "array" {
            return Err(invalid("not an array"));
        }
        if !raw.storage_transformers.is_empty() {
            return Err(unsupported("a storage transformer"));
        }
        let name = raw.data_type.name();
        let data_type =
            DataType::from_v3(name).ok_or_else(|| unsupported(format!("data type {name}")))?;
        if raw.chunk_grid.name() != "regular" {
            return Err(unsupported(format!("chunk grid {}", raw.chunk_grid.name())));
        }
        let object = raw.chunk_grid.sizes("chunk_shape")?;
        let separator = |default: char| match raw.chunk_key_encoding.text("separator") {
            None => Ok(default),
            Some("/") => Ok('/'),
            Some(".") => Ok('.'),
            Some(other) => Err(invalid(format!("key separator {other:?}"))),
        };
        let keys = match raw.chunk_key_encoding.name() {
            "default" => KeyStyle { prefix: true, separator: separator('/')? },
            "v2" => KeyStyle { prefix: false, separator: separator('.')? },
            other => return Err(unsupported(format!("chunk key encoding {other}"))),
        };
        let mut codecs = raw.codecs;
        let mut division = Division::None;
        if let Some(at) = codecs.iter().position(|codec| codec.name() == "sharding_indexed") {
            if codecs.len() != 1 {
                return Err(unsupported("a codec around sharding"));
            }
            let sharding = codecs.swap_remove(at);
            let index = Chain::parse(&sharding.codecs("index_codecs")?, 1)?;
            let index_checksum = match index.codecs.as_slice() {
                [] => false,
                [Codec::Crc32c] => true,
                _ => return Err(unsupported("a compressed shard index")),
            };
            let index_at_end = match sharding.text("index_location") {
                None | Some("end") => true,
                Some("start") => false,
                Some(other) => return Err(invalid(format!("index location {other:?}"))),
            };
            division = Division::Shard(Shard {
                chunk: sharding.sizes("chunk_shape")?,
                index_at_end,
                index_big_endian: index.big_endian,
                index_checksum,
            });
            codecs = sharding.codecs("codecs")?;
        }
        let chain = Chain::parse(&codecs, raw.shape.len())?;
        if chain.needs_byte_order && data_type.size() > 1 {
            return Err(invalid("the bytes codec does not state a byte order"));
        }
        let block = match (&division, chain.codecs.as_slice(), codecs.last()) {
            (Division::None, [Codec::Blosc], Some(blosc)) => {
                Some(likely_block(|key| blosc.get(key), data_type.size()))
            }
            _ => None,
        };
        Ok(Self {
            fill: fill(&raw.fill_value, data_type)?,
            shape: raw.shape,
            object,
            division,
            data_type,
            order: chain.order,
            big_endian: chain.big_endian,
            codecs: chain.codecs,
            block,
            keys,
            names: raw
                .dimension_names
                .map(|names| names.into_iter().map(Option::unwrap_or_default).collect()),
        })
    }

    fn parse_v2(json: &Value) -> Result<Self, ArrayError> {
        let raw: V2 = serde_json::from_value(json.clone()).map_err(|e| invalid(e.to_string()))?;
        let Some(text) = raw.dtype.as_str() else {
            return Err(unsupported("a structured data type"));
        };
        let (data_type, big_endian) =
            DataType::from_v2(text).ok_or_else(|| unsupported(format!("data type {text}")))?;
        if let Some(filter) = raw.filters.unwrap_or_default().first() {
            let id = filter.get("id").and_then(Value::as_str).unwrap_or("without a name");
            return Err(unsupported(format!("the filter {id}")));
        }
        let codecs = match &raw.compressor {
            None => Vec::new(),
            Some(compressor) => {
                let setting = |key: &str| compressor.get(key).and_then(Value::as_str);
                let id = setting("id").ok_or_else(|| invalid("a compressor without an id"))?;
                vec![Codec::parse(id, setting)?]
            }
        };
        let blosc = raw.compressor.as_ref().filter(|_| codecs == [Codec::Blosc]);
        let block = blosc.map(|blosc| likely_block(|key| blosc.get(key), data_type.size()));
        let dimensions = 0..raw.shape.len();
        let order = match raw.order.as_deref() {
            None | Some("C") => dimensions.collect(),
            Some("F") => dimensions.rev().collect(),
            Some(other) => return Err(invalid(format!("order {other:?}"))),
        };
        let separator = match raw.dimension_separator.as_deref() {
            None | Some(".") => '.',
            Some("/") => '/',
            Some(other) => return Err(invalid(format!("key separator {other:?}"))),
        };
        Ok(Self {
            fill: fill(&raw.fill_value, data_type)?,
            shape: raw.shape,
            object: raw.chunks,
            division: Division::None,
            data_type,
            order,
            big_endian,
            codecs,
            block,
            keys: KeyStyle { prefix: false, separator },
            names: None,
        })
    }
}

#[derive(Deserialize)]
struct V3 {
    node_type: String,
    shape: Vec<u64>,
    data_type: Named,
    chunk_grid: Named,
    chunk_key_encoding: Named,
    fill_value: Value,
    codecs: Vec<Named>,
    #[serde(default)]
    storage_transformers: Vec<Value>,
    #[serde(default)]
    dimension_names: Option<Vec<Option<String>>>,
}

#[derive(Deserialize)]
struct V2 {
    shape: Vec<u64>,
    chunks: Vec<u64>,
    dtype: Value,
    compressor: Option<Value>,
    #[serde(default)]
    filters: Option<Vec<Value>>,
    #[serde(default)]
    fill_value: Value,
    #[serde(default)]
    order: Option<String>,
    #[serde(default)]
    dimension_separator: Option<String>,
}

/// A Zarr 3 extension point: a name, or a name with settings.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum Named {
    Short(String),
    Long {
        name: String,
        #[serde(default)]
        configuration: Value,
    },
}

impl Named {
    fn name(&self) -> &str {
        match self {
            Self::Short(name) | Self::Long { name, .. } => name,
        }
    }

    fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Short(_) => None,
            Self::Long { configuration, .. } => configuration.get(key),
        }
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    fn sizes(&self, key: &str) -> Result<Vec<u64>, ArrayError> {
        let sizes = self
            .get(key)
            .and_then(Value::as_array)
            .and_then(|values| values.iter().map(Value::as_u64).collect::<Option<Vec<_>>>());
        sizes.ok_or_else(|| invalid(format!("{} has no {key}", self.name())))
    }

    fn codecs(&self, key: &str) -> Result<Vec<Self>, ArrayError> {
        let value = self.get(key).cloned().unwrap_or_default();
        serde_json::from_value(value).map_err(|_| invalid(format!("{} has no {key}", self.name())))
    }
}

/// The codecs of a chunk: at most one transpose, then the byte order, then compression.
struct Chain {
    order: Vec<usize>,
    big_endian: bool,
    /// The byte order was left out, which is only right for samples of one byte.
    needs_byte_order: bool,
    codecs: Vec<Codec>,
}

impl Chain {
    /// Steps after the byte order. Real files have two at most.
    const MAX_CODECS: usize = 4;

    fn parse(codecs: &[Named], dimensions: usize) -> Result<Self, ArrayError> {
        let mut chain = Self {
            order: (0..dimensions).collect(),
            big_endian: false,
            needs_byte_order: false,
            codecs: Vec::new(),
        };
        let mut plain = false;
        for codec in codecs {
            let step = match codec.name() {
                "transpose" if !plain => {
                    let order = codec.sizes("order")?;
                    // Several transposes in a row act on the result of each other.
                    let mut combined = Vec::with_capacity(order.len());
                    for place in order {
                        let place = usize::try_from(place).unwrap_or(usize::MAX);
                        let dimension = chain.order.get(place).copied();
                        combined.push(dimension.ok_or_else(|| invalid("transpose order"))?);
                    }
                    chain.order = combined;
                    continue;
                }
                "bytes" if !plain => {
                    plain = true;
                    match codec.text("endian") {
                        Some("little") => {}
                        Some("big") => chain.big_endian = true,
                        Some(other) => return Err(invalid(format!("byte order {other:?}"))),
                        None => chain.needs_byte_order = true,
                    }
                    continue;
                }
                name => Codec::parse(name, |key| codec.text(key))?,
            };
            if !plain {
                return Err(invalid(format!("{} before the bytes codec", codec.name())));
            }
            if chain.codecs.len() == Self::MAX_CODECS {
                return Err(unsupported(format!("a chain of {} codecs", codecs.len())));
            }
            chain.codecs.push(step);
        }
        if !plain {
            return Err(invalid("no bytes codec"));
        }
        chain.codecs.reverse();
        Ok(chain)
    }
}

/// A fill value as the little-endian bytes of one sample.
fn fill(value: &Value, data_type: DataType) -> Result<[u8; 8], ArrayError> {
    let wrong = || invalid(format!("fill value {value}"));
    let mut out = [0; 8];
    let mut put = |bytes: &[u8]| {
        for (slot, byte) in out.iter_mut().zip(bytes) {
            *slot = *byte;
        }
    };
    if value.is_null() {
        // Zarr 2 leaves the content undefined. Everyone reads zeros.
        return Ok(out);
    }
    if data_type.is_float() {
        if let Some(digits) = value.as_str().and_then(|text| text.strip_prefix("0x")) {
            let bits = u64::from_str_radix(digits, 16).map_err(|_| wrong())?;
            put(&bits.to_le_bytes());
            return Ok(out);
        }
        let number = match value.as_str() {
            Some("NaN") => f64::NAN,
            Some("Infinity") => f64::INFINITY,
            Some("-Infinity") => f64::NEG_INFINITY,
            Some(_) => return Err(wrong()),
            None => value.as_f64().ok_or_else(wrong)?,
        };
        match data_type {
            DataType::F16 => put(&f16_bits(number).to_le_bytes()),
            DataType::F32 => put(&lens_core::num::narrow(number).to_le_bytes()),
            _ => put(&number.to_le_bytes()),
        }
        return Ok(out);
    }
    if let Some(flag) = value.as_bool() {
        put(&[u8::from(flag)]);
        return Ok(out);
    }
    // Whole numbers may be written as 0.0.
    let whole = value.as_i64().map(i128::from).or_else(|| value.as_u64().map(i128::from));
    let whole = whole.or_else(|| whole_number(value.as_f64()?)).ok_or_else(wrong)?;
    let limits: (i128, i128) = match data_type {
        DataType::Bool => (0, 1),
        DataType::I8 => (i8::MIN.into(), i8::MAX.into()),
        DataType::U8 => (0, u8::MAX.into()),
        DataType::I16 => (i16::MIN.into(), i16::MAX.into()),
        DataType::U16 => (0, u16::MAX.into()),
        DataType::I32 => (i32::MIN.into(), i32::MAX.into()),
        DataType::U32 => (0, u32::MAX.into()),
        DataType::I64 => (i64::MIN.into(), i64::MAX.into()),
        _ => (0, u64::MAX.into()),
    };
    if !(limits.0..=limits.1).contains(&whole) {
        return Err(wrong());
    }
    // Two's complement: the low bytes are the same for every width.
    let bytes = whole.to_le_bytes();
    put(bytes.get(..data_type.size()).unwrap_or_default());
    Ok(out)
}

#[expect(clippy::cast_possible_truncation, reason = "whole and below 2^53, checked first")]
fn whole_number(value: f64) -> Option<i128> {
    (value.fract() == 0.0 && value.abs() <= 9_007_199_254_740_992.0).then_some(value as i128)
}

/// The nearest 16-bit float. Not for samples, so it need not be fast.
fn f16_bits(value: f64) -> u16 {
    if value.is_nan() {
        return 0x7e00;
    }
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let magnitude = value.abs();
    // The largest finite value is 65504; from 65520 on, rounding gives infinity.
    if magnitude >= 65520.0 {
        return sign | 0x7c00;
    }
    // Search the 31744 finite patterns, which are ordered by value.
    let (mut low, mut high) = (0_u16, 0x7bff_u16);
    while low < high {
        let middle = low + (high - low) / 2;
        if f16_value(middle) < magnitude { low = middle + 1 } else { high = middle }
    }
    let below = low.saturating_sub(1);
    let (up, down) = (f16_value(low) - magnitude, magnitude - f16_value(below));
    let nearest = if down < up || (down <= up && below % 2 == 0) { below } else { low };
    sign | nearest
}

/// The value of a 16-bit float.
pub(crate) fn f16_value(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f64::from(bits & 0x3ff);
    sign * match exponent {
        0 => fraction * 2_f64.powi(-24),
        31 if bits & 0x3ff == 0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + fraction / 1024.0) * 2_f64.powi(exponent - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use serde_json::json;

    fn v3(codecs: Value) -> Value {
        json!({
            "zarr_format": 3, "node_type": "array",
            "shape": [3, 100, 200],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 64, 64]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 7,
            "codecs": codecs,
            "attributes": {}
        })
    }

    const LITTLE: &str = r#"{"name": "bytes", "configuration": {"endian": "little"}}"#;

    fn little() -> Value {
        serde_json::from_str(LITTLE).unwrap()
    }

    #[test]
    fn zarr_3_arrays_are_understood() {
        let blosc = json!({"name": "blosc", "configuration": {"cname": "zstd", "typesize": 2}});
        let meta = ArrayMeta::parse(&v3(json!([little(), blosc, "crc32c"]))).unwrap();
        assert_eq!(meta.data_type, DataType::U16);
        assert_eq!(meta.chunk(), [1, 64, 64]);
        assert_eq!(meta.chunk_bytes(), 8192);
        assert_eq!(meta.codecs, [Codec::Crc32c, Codec::Blosc], "undone from the outside in");
        assert_eq!(meta.block, None, "a checksum is about all of the bytes");
        assert_eq!(meta.fill, [7, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(meta.key(&[0, 1, 2]), "c/0/1/2");
    }

    #[test]
    fn zarr_2_arrays_are_understood() {
        let mut json = json!({
            "zarr_format": 2, "shape": [100, 200], "chunks": [64, 64], "dtype": ">i2",
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1},
            "fill_value": -1, "filters": null, "order": "F"
        });
        let meta = ArrayMeta::parse(&json).unwrap();
        assert_eq!((meta.data_type, meta.big_endian), (DataType::I16, true));
        assert_eq!(meta.order, [1, 0]);
        assert_eq!(meta.fill[..2], [0xff, 0xff]);
        assert_eq!(meta.key(&[1, 2]), "1.2");
        json["dimension_separator"] = json!("/");
        assert_eq!(ArrayMeta::parse(&json).unwrap().key(&[1, 2]), "1/2");
        json["filters"] = json!([{"id": "delta"}]);
        assert_eq!(
            ArrayMeta::parse(&json).unwrap_err().to_string(),
            "the filter delta is not supported"
        );
    }

    #[test]
    fn shards_are_understood() {
        let sharding = json!({"name": "sharding_indexed", "configuration": {
            "chunk_shape": [1, 32, 32],
            "codecs": [little(), {"name": "zstd", "configuration": {"level": 0}}],
            "index_codecs": [little(), {"name": "crc32c"}],
        }});
        let meta = ArrayMeta::parse(&v3(json!([sharding]))).unwrap();
        assert_eq!(meta.object, [1, 64, 64]);
        assert_eq!(meta.chunk(), [1, 32, 32]);
        let Division::Shard(shard) = &meta.division else { panic!("{meta:?}") };
        assert!(shard.index_at_end && shard.index_checksum && !shard.index_big_endian);
        assert_eq!(meta.codecs, [Codec::Zstd]);

        let uneven = json!({"name": "sharding_indexed", "configuration": {
            "chunk_shape": [1, 48, 32], "codecs": [little()], "index_codecs": [little()],
        }});
        assert!(matches!(ArrayMeta::parse(&v3(json!([uneven]))), Err(ArrayError::Invalid(_))));
    }

    /// Whoever ignored such a codec would take the bytes that it left for an index.
    #[test]
    fn a_codec_around_shards_is_refused() {
        let sharding = json!({"name": "sharding_indexed", "configuration": {
            "chunk_shape": [1, 32, 32], "codecs": [little()], "index_codecs": [little()],
        }});
        assert!(ArrayMeta::parse(&v3(json!([sharding]))).is_ok());
        let transpose = json!({"name": "transpose", "configuration": {"order": [0, 2, 1]}});
        for codecs in [json!([sharding, "zstd"]), json!([transpose, sharding])] {
            assert_eq!(
                ArrayMeta::parse(&v3(codecs)).unwrap_err().to_string(),
                "a codec around sharding is not supported"
            );
        }
    }

    #[test]
    fn transposes_add_up() {
        let transpose =
            |order: [u64; 3]| json!({"name": "transpose", "configuration": {"order": order}});
        let meta =
            ArrayMeta::parse(&v3(json!([transpose([2, 0, 1]), transpose([1, 2, 0]), little()])));
        assert_eq!(meta.unwrap().order, [0, 1, 2]);
        let meta = ArrayMeta::parse(&v3(json!([transpose([2, 0, 0]), little()])));
        assert!(matches!(meta, Err(ArrayError::Invalid(_))));
    }

    #[test]
    fn what_is_not_understood_is_named() {
        let with = |key: &str, value: Value| {
            let mut json = v3(json!([little()]));
            json[key] = value;
            ArrayMeta::parse(&json).unwrap_err().to_string()
        };
        assert_eq!(with("codecs", json!([little(), "zfp"])), "codec zfp is not supported");
        assert!(with("codecs", json!(["zstd", little()])).contains("zstd before the bytes codec"));
        assert_eq!(with("data_type", json!("complex64")), "data type complex64 is not supported");
        assert!(with("codecs", json!(["bytes"])).contains("byte order"));
        assert!(with("codecs", json!([])).contains("no bytes codec"));
        assert!(with("fill_value", json!(70000)).contains("fill value"));
        assert!(with("shape", json!([1, 2])).contains("differ in length"));
    }

    fn with_compressor(compressor: &Value) -> Result<Vec<Codec>, String> {
        let meta = ArrayMeta::parse(&json!({
            "zarr_format": 2, "shape": [100, 200], "chunks": [64, 64], "dtype": "<u2",
            "compressor": compressor, "fill_value": 0, "filters": [], "order": "C"
        }));
        meta.map(|meta| meta.codecs).map_err(|error| error.to_string())
    }

    fn with_codecs(codecs: &[Value]) -> Result<Vec<Codec>, String> {
        let meta = ArrayMeta::parse(&v3([&[little()], codecs].concat().into()));
        meta.map(|meta| meta.codecs).map_err(|error| error.to_string())
    }

    #[test]
    fn both_versions_of_zarr_know_the_same_codecs() {
        for (name, codec) in [
            ("blosc", Codec::Blosc),
            ("zstd", Codec::Zstd),
            ("gzip", Codec::Gzip),
            ("zlib", Codec::Zlib),
            ("lz4", Codec::Lz4),
            ("crc32c", Codec::Crc32c),
        ] {
            assert_eq!(with_compressor(&json!({"id": name})), Ok(vec![codec]));
            assert_eq!(with_codecs(&[json!(name)]), Ok(vec![codec]));
            assert_eq!(with_codecs(&[json!(format!("numcodecs.{name}"))]), Ok(vec![codec]));
        }
    }

    #[test]
    fn a_codec_that_cannot_be_decoded_is_refused_by_name() {
        let blosc = |cname: &str| {
            let settings = json!({"cname": cname, "clevel": 5});
            let v2 = json!({"id": "blosc", "cname": cname, "clevel": 5});
            (
                with_compressor(&v2),
                with_codecs(&[json!({"name": "blosc", "configuration": settings})]),
            )
        };
        for cname in ["blosclz", "lz4", "lz4hc", "zlib", "zstd"] {
            assert_eq!(blosc(cname), (Ok(vec![Codec::Blosc]), Ok(vec![Codec::Blosc])));
        }
        let snappy = Err("Blosc with snappy is not supported".to_owned());
        assert_eq!(blosc("snappy"), (snappy.clone(), snappy));

        for name in ["bz2", "lzma", "blosc2", "zfpy", "shuffle", "numcodecs.bz2", ""] {
            let refused = Err(format!("codec {name} is not supported"));
            assert_eq!(with_compressor(&json!({"id": name})), refused);
            assert_eq!(with_codecs(&[json!(name)]), refused);
        }
        let in_front = json!({"name": "crc32c", "configuration": {"location": "start"}});
        assert_eq!(
            with_codecs(&[in_front]),
            Err("a checksum at the start is not supported".to_owned())
        );
        assert!(with_compressor(&json!({"level": 1})).unwrap_err().contains("without an id"));
    }

    #[test]
    fn a_chain_has_an_end() {
        let chain = |length| with_codecs(&vec![json!("crc32c"); length]).map(|codecs| codecs.len());
        assert_eq!(chain(4), Ok(4));
        assert_eq!(chain(5), Err("a chain of 6 codecs is not supported".to_owned()));
    }

    #[test]
    fn only_small_chunks_may_be_compressed_more_than_once() {
        let with = |megabytes: u64, codecs: &[&str]| {
            let compression = codecs.iter().map(|codec| json!(codec));
            let mut json = v3([little()].into_iter().chain(compression).collect());
            json["data_type"] = json!("uint64");
            json["chunk_grid"]["configuration"]["chunk_shape"] = json!([megabytes, 128, 1024]);
            ArrayMeta::parse(&json)
                .map(|meta| meta.chunk_bytes())
                .map_err(|error| error.to_string())
        };
        assert_eq!(with(8, &["blosc", "gzip"]), Ok(8 << 20));
        let refused = Err("a chunk of 9 MB that is compressed 2 times is not supported".to_owned());
        assert_eq!(with(9, &["blosc", "gzip"]), refused);
        assert_eq!(with(9, &["crc32c", "blosc", "crc32c", "gzip"]), refused);
        assert_eq!(with(4, &["blosc", "zstd", "gzip"]), Ok(4 << 20));
        assert_eq!(
            with(5, &["blosc", "zstd", "gzip"]),
            Err("a chunk of 5 MB that is compressed 3 times is not supported".to_owned())
        );
        // One compressor may make a chunk of any size, and a checksum is no compressor.
        assert_eq!(with(500, &["crc32c", "zstd", "crc32c", "crc32c"]), Ok(500 << 20));
        assert_eq!(with(1 << 43, &["zstd"]), Ok(1 << 63));
        assert!(with(1 << 43, &["zstd"; 3]).is_err(), "twice that does not fit into 64 bits");
    }

    #[test]
    fn fill_values_come_in_many_forms() {
        let float = |value: Value| fill(&value, DataType::F32).unwrap();
        let bytes = |value: f32| [value.to_le_bytes(), [0; 4]].concat();
        assert_eq!(float(json!("-Infinity")).to_vec(), bytes(f32::NEG_INFINITY));
        assert_eq!(float(json!("0x7fc00001")).to_vec(), bytes(f32::from_bits(0x7fc0_0001)));
        assert_eq!(float(json!(1)).to_vec(), bytes(1.0));
        assert_eq!(fill(&json!(true), DataType::Bool).unwrap()[0], 1);
        assert_eq!(fill(&json!(3.0), DataType::U8).unwrap()[0], 3);
        assert_eq!(fill(&json!(u64::MAX), DataType::U64).unwrap(), [0xff; 8]);
        assert!(fill(&json!(3.5), DataType::U8).is_err());
        assert!(fill(&json!("nan"), DataType::F32).is_err());
    }

    #[test]
    fn half_floats_round_to_even() {
        assert_eq!(f16_bits(1.0), 0x3c00);
        assert_eq!(f16_bits(-2.0), 0xc000);
        assert_eq!(f16_bits(65504.0), 0x7bff);
        assert_eq!(f16_bits(65520.0), 0x7c00);
        assert_eq!(f16_bits(1.0 + 1.0 / 2048.0), 0x3c00, "halfway goes to the even neighbour");
        assert_eq!(f16_bits(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f16_bits(0.0), 0);
    }

    proptest! {
        #[test]
        fn every_half_float_survives(bits in 0_u16..0x7c00, negative: bool) {
            let bits = if negative { bits | 0x8000 } else { bits };
            prop_assert_eq!(f16_bits(f16_value(bits)), bits);
        }

        /// Damaged metadata is refused, never a crash.
        #[test]
        fn garbage_is_an_error(
            field in prop::sample::select(vec![
                "shape", "data_type", "chunk_grid", "chunk_key_encoding", "fill_value", "codecs",
            ]),
            value in prop_oneof![
                Just(Value::Null), Just(json!(-1)), Just(json!([[]])), Just(json!({"name": 3})),
                Just(json!([u64::MAX, u64::MAX, u64::MAX])), Just(json!("")),
            ],
        ) {
            let mut json = v3(json!([little()]));
            json[field] = value;
            let _ = ArrayMeta::parse(&json);
        }
    }
}
