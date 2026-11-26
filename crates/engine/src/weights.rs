//! Read-only access to a directory of safetensors shards.

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

struct Entry {
    file: usize,
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct Tensor<'a> {
    pub name: String,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

impl Tensor<'_> {
    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    pub fn cols(&self) -> usize {
        self.shape[1..].iter().product()
    }

    /// The values widened to f32.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype {
            "BF16" => self
                .data
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect(),
            "F32" => self
                .data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            other => bail!("tensor {} has unsupported dtype {other}", self.name),
        })
    }
}

pub struct Checkpoint {
    paths: Vec<PathBuf>,
    maps: Vec<Mmap>,
    index: HashMap<String, Entry>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("listing {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            bail!("no .safetensors files in {}", dir.display());
        }
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for (file, path) in paths.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
            let map = unsafe { Mmap::map(&f) }?;
            let header_len = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
            let header: serde_json::Value = serde_json::from_slice(&map[8..8 + header_len])
                .with_context(|| format!("parsing the header of {}", path.display()))?;
            let base = 8 + header_len;
            for (name, meta) in header.as_object().ok_or_else(|| anyhow!("bad safetensors header"))? {
                if name == "__metadata__" {
                    continue;
                }
                let offsets = meta["data_offsets"].as_array().ok_or_else(|| anyhow!("no data_offsets"))?;
                index.insert(
                    name.clone(),
                    Entry {
                        file,
                        dtype: meta["dtype"].as_str().unwrap_or("").to_string(),
                        shape: meta["shape"]
                            .as_array()
                            .ok_or_else(|| anyhow!("no shape"))?
                            .iter()
                            .map(|v| v.as_u64().unwrap_or(0) as usize)
                            .collect(),
                        start: base + offsets[0].as_u64().unwrap_or(0) as usize,
                        end: base + offsets[1].as_u64().unwrap_or(0) as usize,
                    },
                );
            }
            maps.push(map);
        }
        Ok(Self { paths, maps, index })
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<Tensor<'_>> {
        let e = self.index.get(name).ok_or_else(|| anyhow!("tensor {name} is not in the checkpoint"))?;
        Ok(Tensor { name: name.to_string(), dtype: &e.dtype, shape: &e.shape, data: &self.maps[e.file][e.start..e.end] })
    }

    /// Pulls every shard into the page cache with one reader thread per file, so the
    /// (sequential, single-threaded) upload afterwards is not bound by storage latency.
    pub fn prefetch(&self) -> std::thread::JoinHandle<()> {
        let paths = self.paths.clone();
        std::thread::spawn(move || {
            let workers: Vec<_> = paths
                .into_iter()
                .map(|path| {
                    std::thread::spawn(move || {
                        if let Ok(mut f) = File::open(&path) {
                            let mut buf = vec![0u8; 8 << 20];
                            while matches!(f.read(&mut buf), Ok(n) if n > 0) {}
                        }
                    })
                })
                .collect();
            for w in workers {
                let _ = w.join();
            }
        })
    }
}
