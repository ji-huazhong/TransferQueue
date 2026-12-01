//! Unix vectored I/O. Buffer owners remain exported until I/O ends.
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::time::{Duration, Instant};

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyEOFError, PyOSError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;

struct ReceiveLowWater {
    fd: i32,
    original: Option<i32>,
    current: i32,
    maximum: usize,
}

fn socket_option(fd: i32, option: i32) -> io::Result<i32> {
    let mut value = 0i32;
    let mut length = std::mem::size_of_val(&value) as libc::socklen_t;
    if unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            option,
            (&mut value as *mut i32).cast(),
            &mut length,
        )
    } < 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(value)
}

impl ReceiveLowWater {
    fn new(fd: i32, enabled: bool) -> io::Result<Self> {
        let value = if enabled {
            socket_option(fd, libc::SO_RCVLOWAT)?
        } else {
            0
        };
        // A readiness threshold above the receive window can deadlock a small-buffer peer.
        let maximum = if enabled {
            (socket_option(fd, libc::SO_RCVBUF)? / 2).max(1) as usize
        } else {
            1
        };
        Ok(Self {
            fd,
            original: enabled.then_some(value),
            current: value,
            maximum,
        })
    }

    fn set(&mut self, value: usize) -> io::Result<()> {
        let value = value as i32;
        if self.original.is_some() && value != self.current {
            if unsafe {
                libc::setsockopt(
                    self.fd,
                    libc::SOL_SOCKET,
                    libc::SO_RCVLOWAT,
                    (&value as *const i32).cast(),
                    std::mem::size_of_val(&value) as _,
                )
            } < 0
            {
                return Err(io::Error::last_os_error());
            }
            self.current = value;
        }
        Ok(())
    }
}

impl Drop for ReceiveLowWater {
    fn drop(&mut self) {
        if let Some(original) = self.original {
            let _ = self.set(original as usize);
        }
    }
}

fn transfer_all(
    fd: i32,
    buffers: &[PyBuffer<u8>],
    receive: bool,
    timeout: Duration,
    receive_lowat: usize,
) -> io::Result<(usize, usize, usize)> {
    let mut vectors = Vec::new();
    for buffer in buffers {
        if buffer.is_c_contiguous() {
            vectors.push(libc::iovec {
                iov_base: buffer.buf_ptr(),
                iov_len: buffer.len_bytes(),
            });
        } else {
            // A single exported column owns every row, including gaps between rows.
            let stride = buffer.strides()[0] as usize;
            for row in 0..buffer.shape()[0] {
                vectors.push(libc::iovec {
                    iov_base: unsafe { buffer.buf_ptr().cast::<u8>().add(row * stride).cast() },
                    iov_len: buffer.shape()[1],
                });
            }
        }
    }
    let maximum = unsafe { libc::sysconf(libc::_SC_IOV_MAX) }.clamp(1, 1024) as usize;
    let mut remaining_bytes = vectors
        .iter()
        .try_fold(0usize, |total, vector| total.checked_add(vector.iov_len))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "buffer byte total overflow"))?;
    let mut low_water = ReceiveLowWater::new(fd, receive_lowat != 0)?;
    let (mut index, mut bytes, mut calls, mut waits) = (0, 0, 0, 0);
    let mut deadline = Instant::now() + timeout;
    while index < vectors.len() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::from(io::ErrorKind::TimedOut));
        }
        // Poll can wait for a useful batch, but must also wake for the final short tail.
        // This connection is exclusively owned by the caller until transfer returns.
        low_water.set(receive_lowat.min(remaining_bytes).min(low_water.maximum))?;
        let count = maximum.min(vectors.len() - index);
        let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
        message.msg_iov = vectors[index..].as_mut_ptr();
        message.msg_iovlen = count as _;
        calls += 1;
        // PyBuffer keeps each allocation exported; no Rust slice aliases its payload.
        // Per-call nonblocking flags leave the Python socket's mode unchanged.
        let transferred = unsafe {
            if receive {
                libc::recvmsg(fd, &mut message, libc::MSG_DONTWAIT)
            } else {
                libc::sendmsg(fd, &message, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL)
            }
        };
        if transferred < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if error.kind() != io::ErrorKind::WouldBlock {
                return Err(error);
            }
            let mut poll = libc::pollfd {
                fd,
                events: if receive { libc::POLLIN } else { libc::POLLOUT },
                revents: 0,
            };
            let millis = (remaining.as_secs_f64() * 1000.0)
                .ceil()
                .min(i32::MAX as f64) as i32;
            waits += 1;
            if unsafe { libc::poll(&mut poll, 1, millis) } < 0 {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
            continue;
        }
        if transferred == 0 {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        deadline = Instant::now() + timeout;
        bytes += transferred as usize;
        remaining_bytes -= transferred as usize;
        let mut consumed = transferred as usize;
        while consumed > 0 {
            let length = vectors[index].iov_len;
            if consumed >= length {
                consumed -= length;
                index += 1;
            } else {
                // The kernel consumed a prefix; the remaining pointer stays in this export.
                vectors[index].iov_base =
                    unsafe { vectors[index].iov_base.cast::<u8>().add(consumed).cast() };
                vectors[index].iov_len -= consumed;
                consumed = 0;
            }
        }
    }
    Ok((bytes, calls, waits))
}

fn supported_layout(buffer: &PyBuffer<u8>) -> bool {
    if buffer.is_c_contiguous() || buffer.len_bytes() == 0 {
        return true;
    }
    if buffer.dimensions() != 2 || buffer.suboffsets().is_some() {
        return false;
    }
    let shape = buffer.shape();
    let strides = buffer.strides();
    strides[1] == 1
        && strides[0] >= shape[1] as isize
        && (shape[0] - 1)
            .checked_mul(strides[0] as usize)
            .and_then(|offset| offset.checked_add(shape[1]))
            .is_some_and(|span| span <= isize::MAX as usize)
}

/// Return (bytes transferred, sendmsg/recvmsg attempts, poll calls).
/// Callers must not resize payloads or reuse destinations until this returns.
#[pyfunction]
#[pyo3(signature = (fd, buffers, *, receive=false, timeout=200.0, receive_lowat=0))]
fn transfer(
    py: Python<'_>,
    fd: i32,
    mut buffers: Vec<PyBuffer<u8>>,
    receive: bool,
    timeout: f64,
    receive_lowat: usize,
) -> PyResult<(usize, usize, usize)> {
    if receive_lowat > i32::MAX as usize || (receive_lowat != 0 && !receive) {
        return Err(PyValueError::new_err(
            "receive_lowat must fit a positive C int and requires receive=True",
        ));
    }
    let duration = Duration::try_from_secs_f64(timeout)
        .map_err(|_| PyValueError::new_err("timeout must be finite and positive"))?;
    if duration.is_zero() || Instant::now().checked_add(duration).is_none() {
        return Err(PyValueError::new_err("timeout must be finite and positive"));
    }
    if buffers
        .iter()
        .any(|buffer| !supported_layout(buffer) || (receive && buffer.readonly()))
    {
        return Err(PyValueError::new_err(
            "contiguous bytes or nonoverlapping contiguous byte rows required; receive buffers must be writable",
        ));
    }
    buffers.retain(|buffer| buffer.len_bytes() > 0);
    if buffers.is_empty() {
        return Ok((0, 0, 0));
    }
    // A private descriptor prevents close/reuse of the caller's fd from retargeting I/O.
    // shutdown() on the original socket still interrupts this shared socket description.
    let duplicate = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if duplicate < 0 {
        return Err(io::Error::last_os_error().into());
    }
    let socket = unsafe { OwnedFd::from_raw_fd(duplicate) };
    py.detach(|| {
        transfer_all(
            socket.as_raw_fd(),
            &buffers,
            receive,
            duration,
            receive_lowat,
        )
    })
    .map_err(|error| match error.kind() {
        io::ErrorKind::UnexpectedEof => PyEOFError::new_err("peer closed before payload completed"),
        io::ErrorKind::TimedOut => PyTimeoutError::new_err("native TCP transfer timed out"),
        _ => PyOSError::new_err((error.raw_os_error().unwrap_or(0), error.to_string())),
    })
}

#[pymodule]
fn _native_io(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(transfer, module)?)?;
    Ok(())
}
