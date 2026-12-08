// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Opt-in copy diagnostics. No affinity, memory policy or page migration.
use crate::trace;
use std::{
    mem::MaybeUninit,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    trace::enabled()
        && *ENABLED.get_or_init(|| std::env::var("TQ_TRACE_COPY_DETAIL").as_deref() == Ok("1"))
}

#[derive(Default)]
pub struct Sampling(AtomicU64);
impl Sampling {
    /// Select one rotating task in the first and each subsequent eighth call.
    /// This is a diagnostic sample, never a payload-weighted distribution.
    pub fn task(&self, count: usize) -> Option<usize> {
        if !enabled() || count == 0 {
            return None;
        }
        selected(self.0.fetch_add(1, Ordering::Relaxed), count)
    }
}

fn selected(sequence: u64, count: usize) -> Option<usize> {
    (count > 0 && sequence.is_multiple_of(8)).then(|| (sequence / 8) as usize % count)
}

pub fn cpu_node() -> [u64; 2] {
    #[cfg(target_os = "linux")]
    {
        let (mut cpu, mut node) = (0u32, 0u32);
        // Linux getcpu is observation only, with no CPU or page placement effect.
        if unsafe { libc::syscall(libc::SYS_getcpu, &mut cpu, &mut node, 0usize) } == 0 {
            return [u64::from(cpu), u64::from(node)];
        }
    }
    [u64::MAX; 2]
}

pub fn ready_wait(name: &'static str, start: u64, id: u64, bytes: usize, pieces: usize) {
    if start == 0 {
        return;
    }
    let end = trace::now();
    let [cpu, node] = cpu_node();
    trace::record(
        name,
        start,
        end.saturating_sub(start),
        bytes as u64,
        0,
        [id, cpu, node, pieces as u64],
    );
}

fn page_addresses(pointer: usize, length: usize, page_size: usize) -> Vec<usize> {
    if length == 0 || page_size == 0 {
        return vec![];
    }
    let mut pages: Vec<_> = [0, length / 2, length - 1]
        .into_iter()
        .filter_map(|offset| pointer.checked_add(offset))
        .map(|address| address / page_size * page_size)
        .collect();
    pages.sort_unstable();
    pages.dedup();
    pages
}

fn query(pages: &[usize]) -> Vec<i32> {
    #[cfg(target_os = "linux")]
    {
        let pointers: Vec<_> = pages.iter().map(|&p| p as *mut libc::c_void).collect();
        let mut status = vec![-libc::EIO; pages.len()];
        // SAFETY: all arrays have count elements. nodes=NULL selects query-only
        // mode: no migration or policy change. Kernel reports nonresident pages
        // without touching/faulting their contents; raw addresses are not logged.
        let result = unsafe {
            libc::syscall(
                libc::SYS_move_pages,
                0i32,
                pages.len() as libc::c_ulong,
                pointers.as_ptr(),
                std::ptr::null::<i32>(),
                status.as_mut_ptr(),
                0i32,
            )
        };
        if result < 0 {
            status.fill(
                -std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO),
            );
        }
        status
    }
    #[cfg(not(target_os = "linux"))]
    vec![-libc::ENOSYS; pages.len()]
}

// kpageflags: compound head/tail, hugetlb and THP. Never retain frame numbers.
const PAGE_TYPE_FLAGS: u64 = (1 << 15) | (1 << 16) | (1 << 17) | (1 << 22);

fn resident_frame(entry: u64) -> Result<u64, i32> {
    if entry & (1 << 63) == 0 {
        return Err(-libc::ENOENT);
    }
    let frame = entry & ((1 << 55) - 1);
    // Linux masks PFNs without CAP_SYS_ADMIN. Zero cannot establish page type.
    if frame == 0 {
        return Err(-libc::EACCES);
    }
    Ok(frame)
}

fn page_types(pages: &[usize], page_size: usize) -> Vec<Result<u64, i32>> {
    #[cfg(target_os = "linux")]
    {
        use std::{fs::File, os::unix::fs::FileExt};
        fn errno(error: std::io::Error) -> i32 {
            -error.raw_os_error().unwrap_or(libc::EIO)
        }
        fn entry(file: &File, index: u64) -> Result<u64, i32> {
            let mut bytes = [0; 8];
            file.read_exact_at(&mut bytes, index.checked_mul(8).ok_or(-libc::EOVERFLOW)?)
                .map_err(errno)?;
            Ok(u64::from_ne_bytes(bytes))
        }
        static FILES: OnceLock<Result<(File, File), i32>> = OnceLock::new();
        let files = FILES.get_or_init(|| {
            Ok((
                File::open("/proc/self/pagemap").map_err(errno)?,
                File::open("/proc/kpageflags").map_err(errno)?,
            ))
        });
        pages
            .iter()
            .map(|address| {
                let (map, flags) = files.as_ref().map_err(|&error| error)?;
                let frame = resident_frame(entry(map, (address / page_size) as u64)?)?;
                Ok(entry(flags, frame)? & PAGE_TYPE_FLAGS)
            })
            .collect()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = page_size;
        vec![Err(-libc::ENOSYS); pages.len()]
    }
}

/// Immediate queries of currently borrowed slices. The observer retains no
/// pointers or borrows after returning and never reads uninitialized output.
pub fn pages(id: u64, after: bool, source: &[u8], destination: &[MaybeUninit<u8>]) {
    let start = trace::now();
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size <= 0 {
        trace::record(
            "copy.page_query",
            start,
            trace::now() - start,
            0,
            -libc::ENOSYS,
            [id, u64::from(after), 0, 0],
        );
        return;
    }
    let source_pages = page_addresses(source.as_ptr() as usize, source.len(), size as usize);
    let mut pages = source_pages.clone();
    pages.extend(page_addresses(
        destination.as_ptr() as usize,
        destination.len(),
        size as usize,
    ));
    let statuses = query(&pages);
    let types = page_types(&pages, size as usize);
    let end = trace::now();
    let [cpu, node] = cpu_node();
    trace::record(
        "copy.page_query",
        start,
        end.saturating_sub(start),
        0,
        0,
        [id, u64::from(after), pages.len() as u64, size as u64],
    );
    for (i, (status, page_type)) in statuses.into_iter().zip(types).enumerate() {
        let name = match (i < source_pages.len(), after) {
            (true, false) => "copy.source_page_before",
            (false, false) => "copy.destination_page_before",
            (true, true) => "copy.source_page_after",
            (false, true) => "copy.destination_page_after",
        };
        trace::record(
            name,
            end,
            0,
            0,
            status.min(0),
            [
                id,
                cpu,
                node,
                if status >= 0 { status as u64 } else { u64::MAX },
            ],
        );
        let type_name = match (i < source_pages.len(), after) {
            (true, false) => "copy.source_page_type_before",
            (false, false) => "copy.destination_page_type_before",
            (true, true) => "copy.source_page_type_after",
            (false, true) => "copy.destination_page_type_after",
        };
        trace::record(
            type_name,
            end,
            0,
            0,
            page_type.err().unwrap_or(0),
            [id, i as u64, page_type.unwrap_or(0), 0],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_rotates_tasks_without_changing_payload_work() {
        assert_eq!(selected(0, 0), None);
        assert_eq!(selected(0, 32), Some(0));
        assert_eq!(selected(1, 32), None);
        assert_eq!(selected(8, 32), Some(1));
        assert_eq!(selected(256, 32), Some(0));
    }

    #[test]
    fn samples_only_pages_intersecting_live_range_and_deduplicates() {
        assert_eq!(page_addresses(4095, 2, 4096), [0, 4096]);
        assert_eq!(page_addresses(1024, 10, 4096), [0]);
        assert!(page_addresses(0, 0, 4096).is_empty());
        assert!(page_addresses(0, 1, 0).is_empty());
        assert_eq!(page_addresses(0, 65537, 65536), [0, 65536]);
    }

    #[test]
    fn missing_or_masked_frames_do_not_claim_base_pages() {
        assert_eq!(resident_frame(0), Err(-libc::ENOENT));
        assert_eq!(resident_frame(1 << 62), Err(-libc::ENOENT));
        assert_eq!(resident_frame(1 << 63), Err(-libc::EACCES));
        assert_eq!(resident_frame((1 << 63) | (1 << 56) | 731), Ok(731));
        assert_eq!(PAGE_TYPE_FLAGS.count_ones(), 4);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn query_reports_nodes_or_explicit_errors_without_modifying_payload() {
        let bytes = vec![73u8; 128 * 1024];
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let pages = page_addresses(bytes.as_ptr() as usize, bytes.len(), size);
        let values = query(&pages);
        assert_eq!(values.len(), pages.len());
        assert!(
            values
                .iter()
                .all(|&s| s >= 0 || s == -libc::EPERM || s == -libc::EACCES || s == -libc::ENOSYS)
        );
        assert!(bytes.iter().all(|&byte| byte == 73));
        let types = page_types(&pages, size);
        assert_eq!(types.len(), pages.len());
        assert!(types.iter().all(|result| match result {
            Ok(flags) => flags & !PAGE_TYPE_FLAGS == 0,
            Err(error) => *error < 0,
        }));
        assert!(bytes.iter().all(|&byte| byte == 73));
    }
}
