//! Checked access to encoded checkpoint weights. Offsets are payload-relative.

use std::{borrow::Cow, fs::File, io, sync::{Arc, Mutex}};
#[path = "host_weight_cache.rs"]
mod host_weight_cache;
use host_weight_cache::HostWeightCache;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};

pub trait WeightSource: Send + Sync {
    /// Return exactly len bytes in the requested range, or an error.
    fn read_range(&self, offset: usize, len: usize) -> io::Result<Cow<'_, [u8]>>;

    /// Fill caller-owned storage with the exact requested range.
    fn read_into(&self, offset: usize, target: &mut [u8]) -> io::Result<()> {
        let bytes = self.read_range(offset, target.len())?;
        if bytes.len() != target.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short weight range"));
        }
        target.copy_from_slice(&bytes);
        Ok(())
    }
}

fn range_error() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "weight range extends beyond the payload")
}

fn checked_end(offset: usize, len: usize, payload_len: usize) -> io::Result<usize> {
    offset.checked_add(len).filter(|&end| end <= payload_len).ok_or_else(range_error)
}

impl WeightSource for Vec<u8> {
    fn read_range(&self, offset: usize, len: usize) -> io::Result<Cow<'_, [u8]>> {
        let end = checked_end(offset, len, self.len())?;
        Ok(Cow::Borrowed(&self[offset..end]))
    }
}

/// Retains the original file handle across reads. The checkpoint is expected
/// to stay unchanged while the model is loaded. A subsequent short read
/// returns an I/O error even if the initial metadata looked valid.
pub struct FileWeights {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    data_offset: u64,
    payload_len: usize,
    host_cache: Option<Mutex<HostWeightCache>>,
}

impl FileWeights {
    pub fn new(file: File, data_offset: u64, payload_len: usize) -> io::Result<Self> {
        Self::for_host_matrices(file, data_offset, payload_len, false)
    }

    pub(crate) fn for_host_matrices(
        file: File, data_offset: u64, payload_len: usize, auto_enabled: bool,
    ) -> io::Result<Self> {
        let file_size = file.metadata()?.len();
        let end = u64::try_from(payload_len).ok()
            .and_then(|size| data_offset.checked_add(size)).ok_or_else(range_error)?;
        if end > file_size {
            return Err(range_error());
        }
        let maximum = HostWeightCache::configured_maximum(auto_enabled)?;
        Ok(Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            data_offset,
            payload_len,
            host_cache: (maximum > 0).then(|| Mutex::new(HostWeightCache::new(maximum))),
        })
    }
    /// Execute on immutable encoded bytes. Only host consumers use this path;
    /// uploads and full resident dense weights never duplicate themselves in the cache.
    pub(crate) fn with_host_matrix<T>(
        &self, offset: usize, len: usize, compute: impl FnOnce(&[u8]) -> io::Result<T>,
    ) -> io::Result<T> {
        let end = checked_end(offset, len, self.payload_len)?;
        let Some(cache) = &self.host_cache else {
            return compute(&self.read_range(offset, len)?);
        };
        let lock = || cache.lock().map_err(|_| io::Error::other("host weight cache lock poisoned"));
        let key = (offset, len);
        let found = lock()?.lookup(key);
        if let Some(bytes) = found {
            // Preserve the short-read contract even for a previously retained matrix.
            #[cfg(unix)]
            let file_size = self.file.metadata()?.len();
            #[cfg(not(unix))]
            let file_size = self.file.lock().map_err(|_| io::Error::other("weight file lock poisoned"))?.metadata()?.len();
            if file_size < self.data_offset + end as u64 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated weight matrix"));
            }
            return compute(&bytes);
        }
        // Neither file I/O nor matrix execution holds the cache mutex.
        let bytes = Arc::new(self.read_range(offset, len)?.into_owned());
        lock()?.retain(key, &bytes);
        compute(&bytes)
    }
}

impl WeightSource for FileWeights {
    fn read_range(&self, offset: usize, len: usize) -> io::Result<Cow<'_, [u8]>> {
        checked_end(offset, len, self.payload_len)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len)
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
        bytes.resize(len, 0);
        self.read_into(offset, &mut bytes)?;
        Ok(Cow::Owned(bytes))
    }

    fn read_into(&self, offset: usize, target: &mut [u8]) -> io::Result<()> {
        checked_end(offset, target.len(), self.payload_len)?;
        let position = self.data_offset + offset as u64;
        #[cfg(unix)]
        self.file.read_exact_at(target, position)?;
        #[cfg(not(unix))]
        {
            let mut file = self.file.lock().map_err(|_| io::Error::other("weight file lock poisoned"))?;
            file.seek(SeekFrom::Start(position))?;
            file.read_exact(target)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn vec_reads_borrow_the_exact_checked_range() {
        let weights = vec![10, 20, 30];
        assert!(matches!(weights.read_range(1, 2).unwrap(), Cow::Borrowed(&[20, 30])));
        assert!(weights.read_range(usize::MAX, 2).is_err());
    }

    #[test]
    fn file_ranges_are_relative_and_truncation_returns_eof() {
        let path = std::env::temp_dir().join(format!("tuleelk-weights-{}.gguf", uuid::Uuid::new_v4()));
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
        }
        let _cleanup = Cleanup(path.clone());
        let mut file = File::options().create_new(true).write(true).open(&path).unwrap();
        file.write_all(&[90, 91, 10, 20, 30]).unwrap();
        let mut weights = FileWeights::new(File::open(&path).unwrap(), 2, 3).unwrap();
        assert_eq!(weights.read_range(1, 2).unwrap().as_ref(), &[20, 30]);
        assert!(weights.read_range(2, 2).is_err());
        let mut target = [0; 2];
        weights.read_into(1, &mut target).unwrap();
        assert_eq!(target, [20, 30]);
        assert!(weights.read_into(2, &mut target).is_err());
        weights.host_cache = Some(Mutex::new(HostWeightCache::with_test_limit(8)));
        for _ in 0..3 {
            weights.with_host_matrix(1, 2, |bytes| { assert_eq!(bytes, &[20, 30]); Ok(()) }).unwrap();
        }
        assert!(weights.with_host_matrix(usize::MAX, 1, |_| Ok(())).is_err());
        file.set_len(3).unwrap();
        assert_eq!(weights.with_host_matrix(1, 2, |_| Ok(())).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(weights.read_range(1, 2).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(weights.read_into(1, &mut target).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    }
}
