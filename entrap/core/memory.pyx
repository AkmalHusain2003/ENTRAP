# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False
# Memory-management utilities; no separate scientific algorithm is implemented here.

import gc
import tempfile
import uuid
from pathlib import Path
import numpy as np

cdef class Memory_Manager:
    cdef public object temp_dir
    cdef list _files
    cdef list _arrays
    cdef bint _owns_dir
    cdef bint _closed

    def __init__(self, base_dir=None):
        self._owns_dir = base_dir is None
        self.temp_dir = Path(base_dir) if base_dir is not None else Path(tempfile.mkdtemp(prefix='entrap_'))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self._files, self._arrays = [], []
        self._closed = False

    def create(self, tuple shape, dtype=np.float64, name=None):
        if self._closed: raise RuntimeError('Memory_Manager is already closed')
        idx = len(self._files)
        fname = self.temp_dir / (f'{name}_{uuid.uuid4().hex}.dat' if name else f'memmap_{uuid.uuid4().hex}.dat')
        mmap = np.memmap(str(fname), dtype=dtype, mode='w+', shape=shape, order='C')
        self._files.append(fname); self._arrays.append(mmap)
        return mmap

    def release(self, array, bint delete_file=True):
        cdef Py_ssize_t idx = -1
        cdef Py_ssize_t i
        for i in range(len(self._arrays)):
            if self._arrays[i] is array: idx = i; break
        if idx < 0: return
        fname = self._files.pop(idx); self._arrays.pop(idx)
        try: array.flush()
        finally:
            mapping = getattr(array, '_mmap', None)
            if mapping is not None and not mapping.closed: mapping.close()
        if delete_file:
            try: fname.unlink(missing_ok=True)
            except OSError: pass

    def cleanup(self):
        if self._closed: return
        for arr in list(self._arrays):
            try:
                arr.flush()
                mapping = getattr(arr, '_mmap', None)
                if mapping is not None and not mapping.closed: mapping.close()
            except Exception: pass
        self._arrays.clear(); gc.collect()
        for fname in self._files:
            try: fname.unlink(missing_ok=True)
            except OSError: pass
        self._files.clear()
        if self._owns_dir:
            try: self.temp_dir.rmdir()
            except OSError: pass
        self._closed = True

    def __enter__(self): return self
    def __exit__(self, exc_type, exc, tb): self.cleanup(); return False
    def __dealloc__(self):
        try: self.cleanup()
        except Exception: pass
