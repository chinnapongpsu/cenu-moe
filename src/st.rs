//! Safetensors shard index with positioned, page-cache-bypassing reads.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::FileExt;
use std::path::Path;

pub fn fail(s: impl Into<String>) -> io::Error {
    io::Error::other(s.into())
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub file: usize,
    pub offset: u64,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub len: usize,
}

pub struct Shards {
    pub files: Vec<File>,
    pub tensors: HashMap<String, Tensor>,
}

/// Disables the unified buffer cache for `f`, so streamed reads measure the
/// device and do not evict the resident working set.
/// Baseline "normal loading": when set, files keep the OS page cache and
/// read-ahead (as mmap/buffered loaders do) and the OS decides what stays.
pub static BUFFERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Capped page-cache tier (`--os-cache-gb`): buffered, but without read-ahead,
/// so the page cache holds exactly the experts the cap accounts for.
pub static NO_READAHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(target_os = "macos")]
pub fn no_cache(f: &File) {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_RDAHEAD: i32 = 45;
    const F_NOCACHE: i32 = 48;
    if BUFFERED.load(std::sync::atomic::Ordering::Relaxed) {
        if NO_READAHEAD.load(std::sync::atomic::Ordering::Relaxed) {
            unsafe {
                fcntl(f.as_raw_fd(), F_RDAHEAD, 0);
            }
        }
        return;
    }
    unsafe {
        fcntl(f.as_raw_fd(), F_NOCACHE, 1);
        fcntl(f.as_raw_fd(), F_RDAHEAD, 0);
    }
}
#[cfg(not(target_os = "macos"))]
pub fn no_cache(_f: &File) {}

impl Shards {
    pub fn open(dir: &Path) -> io::Result<Self> {
        let index = json::parse(&fs::read_to_string(dir.join("model.safetensors.index.json"))?).map_err(io::Error::other)?;
        let mut names: Vec<String> = index["weight_map"].entries().filter_map(|(_, f)| f.as_str().map(str::to_owned)).collect();
        names.sort();
        names.dedup();
        names.retain(|n| !n.contains('/') && !n.contains(".."));
        let mut files = Vec::new();
        let mut tensors = HashMap::new();
        for name in names {
            let mut file = File::open(dir.join(&name))?;
            let mut n = [0; 8];
            file.read_exact(&mut n)?;
            let header = u64::from_le_bytes(n);
            if header > 256 << 20 {
                return Err(fail("invalid tensor header"));
            }
            let mut buf = vec![0; header as usize];
            file.read_exact(&mut buf)?;
            let specs = json::parse(std::str::from_utf8(&buf).map_err(io::Error::other)?).map_err(io::Error::other)?;
            for (key, spec) in specs.entries() {
                if key == "__metadata__" {
                    continue;
                }
                let (Some(a), Some(b)) = (spec["data_offsets"][0].as_u64(), spec["data_offsets"][1].as_u64()) else {
                    return Err(fail(format!("invalid offsets for {key}")));
                };
                tensors.insert(
                    key.to_owned(),
                    Tensor {
                        file: files.len(),
                        offset: 8 + header + a,
                        dtype: spec["dtype"].as_str().unwrap_or("").to_owned(),
                        shape: spec["shape"].members().filter_map(|v| v.as_usize()).collect(),
                        len: b.checked_sub(a).ok_or_else(|| fail("invalid offsets"))? as usize,
                    },
                );
            }
            no_cache(&file);
            files.push(file);
        }
        Ok(Shards { files, tensors })
    }

    pub fn get(&self, name: &str) -> io::Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| fail(format!("missing tensor {name}")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn read_at(&self, file: usize, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.files[file].read_exact_at(buf, offset)
    }

    /// Whole tensor bytes, read in 64 MB pieces by several threads.
    pub fn read(&self, name: &str) -> io::Result<Vec<u8>> {
        let t = self.get(name)?;
        let mut buf = vec![0u8; t.len];
        const PIECE: usize = 64 << 20;
        if t.len <= PIECE {
            self.read_at(t.file, t.offset, &mut buf)?;
            return Ok(buf);
        }
        std::thread::scope(|s| {
            let hs: Vec<_> = buf
                .chunks_mut(PIECE)
                .enumerate()
                .map(|(i, c)| s.spawn(move || self.read_at(t.file, t.offset + (i * PIECE) as u64, c)))
                .collect();
            hs.into_iter().try_for_each(|h| h.join().unwrap())
        })?;
        Ok(buf)
    }

    /// Reads a BF16 tensor, checking its dtype and (optionally) shape.
    pub fn bf16(&self, name: &str, shape: &[usize]) -> io::Result<Vec<u16>> {
        let t = self.get(name)?;
        if t.dtype != "BF16" || (!shape.is_empty() && t.shape != shape) {
            return Err(fail(format!("{name}: expected BF16 {shape:?}, found {} {:?}", t.dtype, t.shape)));
        }
        Ok(crate::math::u16_vec(&self.read(name)?))
    }

    /// Reads a small BF16 or F32 vector as f32.
    pub fn vector(&self, name: &str) -> io::Result<Vec<f32>> {
        let t = self.get(name)?.clone();
        let bytes = self.read(name)?;
        match t.dtype.as_str() {
            "BF16" => Ok(crate::math::bf16_vec(&bytes)),
            "F32" => Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            d => Err(fail(format!("{name}: unsupported dtype {d}"))),
        }
    }

    pub fn i64s(&self, name: &str) -> io::Result<Vec<i64>> {
        let t = self.get(name)?;
        if t.dtype != "I64" {
            return Err(fail(format!("{name}: expected I64")));
        }
        Ok(self.read(name)?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}
