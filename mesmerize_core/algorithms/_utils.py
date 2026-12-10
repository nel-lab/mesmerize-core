from contextlib import contextmanager
import logging
import math
import os
from pathlib import Path
import psutil
from typing import (
    Optional,
    Union,
    Generator,
    Protocol,
    Callable,
    Generic,
    TypeVar,
    Sequence,
    Iterable,
    Mapping,
    Literal,
    runtime_checkable,
)

import caiman as cm
from caiman.base.movies import get_file_size
from caiman.cluster import setup_cluster
from caiman.paths import generate_fname_tot, fn_relocated
from caiman.summary_images import local_correlations
from ipyparallel import DirectView
from multiprocessing.pool import Pool
import numpy as np
import scipy.signal
import scipy.stats

from mesmerize_core.utils import Border


def setup_logging(log_level: Union[int, str] = logging.INFO):
    if isinstance(log_level, str):
        log_level = getattr(logging, log_level)
    logging.basicConfig(
        format="{asctime} - {levelname} - [{filename} {funcName}() {lineno}] - pid {process} - {message}",
        filename=None,
        force=True,
        level=log_level,
        style="{",
    )  # logging level can be DEBUG, INFO, WARNING, ERROR, CRITICAL


RetVal = TypeVar("RetVal")


@runtime_checkable
class CustomCluster(Protocol):
    """
    Protocol for a cluster that is not a multiprocessing pool
    (including ipyparallel.DirectView)
    """

    def map_sync(
        self, fn: Callable[..., RetVal], args: Iterable
    ) -> Sequence[RetVal]: ...

    def __len__(self) -> int:
        """return number of workers"""
        ...


Cluster = Union[Pool, CustomCluster, DirectView]


def get_n_processes(dview: Optional[Cluster]) -> int:
    """Infer number of processes in a multiprocessing or ipyparallel cluster"""
    if isinstance(dview, Pool):
        assert hasattr(dview, "_processes"), "Pool not keeping track of # of processes?"
        return dview._processes  # type: ignore
    elif dview is not None:
        return len(dview)
    else:
        return 1


@contextmanager
def ensure_server(
    dview: Optional[Cluster],
) -> Generator[tuple[Cluster, int], None, None]:
    """
    Context manager that passes through an existing 'dview' or
    opens up a multiprocessing server if none is passed in.
    If a server was opened, closes it upon exit.
    Usage: `with ensure_server(dview) as (dview, n_processes):`
    """
    if dview is not None:
        yield dview, get_n_processes(dview)
    else:
        # no cluster passed in, so open one
        procs_available = psutil.cpu_count()
        if procs_available is None:
            raise RuntimeError("Cannot determine number of processes")

        if "MESMERIZE_N_PROCESSES" in os.environ.keys():
            try:
                n_processes = int(os.environ["MESMERIZE_N_PROCESSES"])
            except ValueError:
                n_processes = procs_available - 1
        else:
            n_processes = procs_available - 1

        # Start cluster for parallel processing
        _, dview, n_processes = setup_cluster(
            backend="multiprocessing", n_processes=n_processes, single_thread=False
        )
        assert isinstance(dview, Pool) and isinstance(
            n_processes, int
        ), "setup_cluster with multiprocessing did not return a Pool"
        try:
            yield dview, n_processes
        finally:
            cm.stop_server(dview=dview)


def avail_bytes_per_process(n_processes: int):
    return psutil.virtual_memory()[1] / n_processes


def estimate_n_pixels_per_process(
    n_processes: int, T: int, dims: tuple[int, ...]
) -> int:
    """
    Estimate a safe number of pixels to allocate to each parallel process at a time
    Taken from CNMF.fit (TODO factor this out in caiman and just import it)
    In the future (after PR #1566) this will be in caiman.source_extraction.cnmf.utilities.
    """
    avail_memory_per_process = avail_bytes_per_process(n_processes) / 2.0**30
    mem_per_pix = 3.6977678498329843e-09
    npx_per_proc = int(avail_memory_per_process / 8.0 / mem_per_pix / T)
    npx_per_proc = int(np.minimum(npx_per_proc, np.prod(dims) // n_processes))
    return npx_per_proc


def fix_multid_subindices(
    movie_path: str, subindices: Union[list, tuple]
) -> Union[list, tuple]:
    """
    Make multidimensional subindices that work for the given file type for caiman.load, given that
    some file types expect subindices as a list and others don't explicitly support multi-D subindices
    and therefore they must be passed as a tuple to work correctly.
    """
    _, ext = os.path.splitext(movie_path)
    if ext in [".tif", ".tiff", ".btf", ".avi", ".mkv"]:
        # formats that expect multi-D subindices as a list
        return list(subindices)
    else:
        return tuple(subindices)


R = TypeVar("R")


class ColumnMappingFunction(Generic[R]):
    """
    Object to map an operation over columns of a movie to avoid running out of memory
    Construct with the kernel function which takes pixels x time matrices and returns anything.
    - lazy: If true, calling returns an iterator to perform operations as it is iterated.
        If false, collects into a list (useful e.g. when the output is None)
    """

    def __init__(self, kernel: Callable[..., R], lazy=True):
        self.kernel = kernel
        self.lazy = lazy

    def _helper(self, args: tuple) -> R:
        movie_path: str = args[0]
        var_name_hdf5: str = args[1]
        row_slice: slice = args[2]
        col_slice: slice = args[3]
        page: Optional[int] = args[4]

        subindices = (slice(None), row_slice, col_slice)
        if page is not None:
            subindices += (page,)
            logging.debug(
                f"In column mapping kernel, page = {page}, cols = {col_slice.start} to {col_slice.stop}"
            )
        else:
            logging.debug(
                f"In column mapping kernel, cols = {col_slice.start} to {col_slice.stop}"
            )

        mov: cm.movie = cm.load(
            movie_path,
            subindices=fix_multid_subindices(movie_path, subindices),
            var_name_hdf5=var_name_hdf5,
        )
        T, *dims = mov.shape

        # flatten to pixels x time
        Yr = mov.reshape((T, -1), order="F").T

        # get slice of flattened pixels
        page_offset = page * dims[0] * dims[1] if page else 0
        pixel_slice = slice(
            page_offset + col_slice.start * dims[0] + row_slice.start,
            page_offset + (col_slice.stop - 1) * dims[0] + row_slice.stop,
        )

        # apply the kernel
        return self.kernel(Yr, pixel_slice, *args[5:])

    def __call__(
        self, movie_path: str, dview: Optional[Cluster], var_name_hdf5="mov", *args
    ) -> Iterable[R]:
        """Perform an operation on non-overlapping chunks of columns that fit into memory"""
        dims, T = get_file_size(movie_path, var_name_hdf5=var_name_hdf5)
        assert isinstance(T, int)  # non-type-stable interface...

        # use n_pixels_per_process from CNMF to avoid running out of memory
        chunk_size = estimate_n_pixels_per_process(get_n_processes(dview), T, dims)
        n_chunks = math.ceil(dims[0] * dims[1] / chunk_size)
        n_column_chunks = min(math.ceil(dims[0] * dims[1] / chunk_size), dims[1])

        # divide movie into chunks of columns
        chunk_col_edges = [int(y) for y in np.linspace(0, dims[1], n_column_chunks + 1)]
        chunk_col_slices = [
            slice(start, end)
            for start, end in zip(chunk_col_edges[:-1], chunk_col_edges[1:])
        ]

        if (n_row_chunks := math.ceil(n_chunks / n_column_chunks)) > 1:
            # subdivide rows as well
            chunk_row_edges = [
                int(x) for x in np.linspace(0, dims[0], n_row_chunks + 1)
            ]
            chunk_row_slices = [
                slice(start, end)
                for start, end in zip(chunk_row_edges[:-1], chunk_row_edges[1:])
            ]
        else:
            chunk_row_slices = [slice(0, dims[0])]

        if len(dims) > 2 and dims[2] > 1:
            pages = range(dims[2])
        else:
            pages = [None]

        map_args = [
            (movie_path, var_name_hdf5, row_slice, col_slice, page) + args
            for page in pages
            for col_slice in chunk_col_slices
            for row_slice in chunk_row_slices
        ]

        if dview is None:
            map_fn = map
        elif isinstance(dview, Pool):
            map_fn = dview.map
        else:
            map_fn = dview.map_sync

        it = map_fn(self._helper, map_args)
        if not self.lazy:
            it = list(it)
        return it


def _save_c_order_mmap_in_chunks_kernel(
    Yr_chunk: np.ndarray, pixel_slice: slice, mmap_fname: str, byte_offset: int,
    valid_pixel_mask: np.ndarray, add_to_movie: Union[float, np.ndarray], filter_sos: Optional[np.ndarray] = None,
    filter_padtype: Optional[Literal['odd', 'even', 'constant']] = 'odd', filter_padlen: Optional[int] = None
):
    """
    Alternative to cm.save_memmap that can load from non-mmap files and uses chunks
    Based on caiman.mmapping.save_portion

    Saves the pixels x time block Yr_chunk, where the pixels in this block are given by pixel_slice.
    Other inputs:
        - mmap_fname: The memmap filename being saved to
        - byte_offset: Bytes into the file to start writing the *first* block
        - valid_pixel_mask: Boolean vector of which pixels in the whole movie should be nonzero
            (index using pixel_slice to get mask for this block)
        - add_to_movie: Constant to add to all valid pixels (either scalar or # pixels-length vector)
        - filter_sos: If non-None, use this filter in second-order-sections format to filter
            across time (typically for high-pass filtering). Adds mean back in after filtering.
        - filter_padtype, filter_padlen: Additional options for sosfiltfilt, used if filter_sos is non-None
    """
    valid_pixels = valid_pixel_mask[pixel_slice]
    c_order_chunk = np.zeros_like(Yr_chunk, dtype=np.float32, order="C")  # pixels x time
    tot_frames = c_order_chunk.shape[1]
    
    # get part of add_to_movie to use
    if isinstance(add_to_movie, np.ndarray):
        add_pixels = add_to_movie.ravel(order='F')[pixel_slice]
        add_pixels = add_pixels[valid_pixels, np.newaxis].astype(np.float32)
    else:
        add_pixels = np.float32(add_to_movie)

    # do the transpose by assigning from F-order to C-order
    c_order_chunk[valid_pixels] = Yr_chunk[valid_pixels] + add_pixels

    # filter now that it's in C order
    if filter_sos is not None:
        # take mean to add back in after filtering
        chunk_mean = np.mean(Yr_chunk[valid_pixels], axis=1, keepdims=True)

        if filter_padlen is not None:
            # make sure the padding length isn't too long
            filter_padlen = min(filter_padlen, tot_frames-1)

        c_order_chunk[valid_pixels] = chunk_mean + scipy.signal.sosfiltfilt(
            filter_sos, c_order_chunk[valid_pixels], axis=1,
            padtype=filter_padtype, padlen=filter_padlen).astype(np.float32)
    

    with open(mmap_fname, "r+b") as f:
        # seek to the start of the chunk
        # guard against accidental fixed-size integers
        idx_start, idx_end = int(pixel_slice.start), int(pixel_slice.stop)
        itemsize = int(c_order_chunk.dtype.itemsize)  # 4 for float32

        f.seek(byte_offset + idx_start * itemsize * tot_frames)
        f.write(c_order_chunk.data)

        computed_position = byte_offset + idx_end * itemsize * tot_frames
        if f.tell() != computed_position:
            logging.critical(f"Error in mmap portion write: at position {f.tell()}")
            logging.critical(
                f"But should be at position {byte_offset} + {idx_end} * {c_order_chunk.dtype.itemsize} * {tot_frames} = {computed_position}"
            )
            f.close()
            raise Exception(
                "Internal error in mmapping: Actual position does not match computed position"
            )


save_c_order_mmap_in_chunks = ColumnMappingFunction(_save_c_order_mmap_in_chunks_kernel, lazy=False)


def save_c_order_mmap_parallel(
    movie_path: str,
    base_name: str,
    dview: Optional[Cluster],
    fr: float,
    var_name_hdf5="mov",
    add_to_movie: Union[float, np.ndarray] = 0.0001,
    border_pixels: Union[int, Border, np.ndarray] = 0,
    highpass_cutoff: float = 0, # in Hz
    highpass_order=4,
    highpass_padtype: Optional[Literal['odd', 'even', 'constant']] = 'odd',
    highpass_padlen: Optional[int] = None,
    existing_output_path: Optional[str] = None,
    existing_output_offset=0
) -> str:
    """
    Alternative to cm.save_memmap that hopefully does better with memory
    add_to_movie: constant to add to each frame - either scalar or array with size matching # of pixels,
        either for whole movie or in the center.
        (default value of 0.0001 emulates default behavior of save_memmap)
    border_pixels: specifies which pixels should be used vs. set to 0. One of the following types:
        - if an int, exclude this many pixels on the border in each dimension
        - if a mapping conforming to "Border" (with at least "left", "right", "top", "bottom" keys),
          set pixels within this border to 0.
        - if a boolean ndarray, it should be the same size as the number of pixels, and true values
          correspond to *valid* pixels; false values will be set to 0.
    highpass_cutoff: if nonzero, use a zero-phase Butterworth highpass filter with this cutoff in Hz
        across time while transposing
    highpass_order: order of the highpass filter, if using.
    fr: Frame rate of movie (needed to make high-pass filter)

    existing_output_path: If given, the path to an existing file to write to instead of creating a new one
    existing_output_offset: Bytes offset to start of writing area in existing file
    """
    # get name of mmap file and create it
    dims, tot_frames = get_file_size(movie_path, var_name_hdf5=var_name_hdf5)
    assert isinstance(tot_frames, int)  # non-type-stable interface...

    if existing_output_path is None:
        # use generate_fname_tot to emulate behavior of save_memmap
        mmap_fname_start = generate_fname_tot(base_name, list(dims), order="C")
        mmap_fname = f"{mmap_fname_start}_frames_{tot_frames}.mmap"
        mmap_fname = os.path.join(os.path.split(movie_path)[0], mmap_fname)
        mmap_fname = fn_relocated(mmap_fname)
        logging.info(f"Creating mmap file: {mmap_fname}")

        d = int(np.prod(dims))
        big_mov = np.memmap(
            mmap_fname, mode="w+", dtype=np.float32, shape=(d, tot_frames), order="C"
        )
        output_path = mmap_fname
        byte_offset = 0
    else:
        big_mov = None
        output_path = existing_output_path
        byte_offset = existing_output_offset

    # make valid pixel mask
    if isinstance(border_pixels, np.ndarray):
        if border_pixels.dtype.kind != 'b':
            raise TypeError('border_pixels, if passed as an ndarray, must be a boolean mask')
        if border_pixels.size != np.prod(dims):
            raise TypeError('border_pixels mask must have the same number of elements as pixels in movie')
        
        valid_mask = border_pixels.ravel(order="F")
    
    else:
        valid_mask_2d = np.zeros(dims, dtype=bool)
        if isinstance(border_pixels, Mapping):
            center_slices = (
                slice(border_pixels['top'], dims[0]-border_pixels['bottom']),
                slice(border_pixels['left'], dims[1]-border_pixels['right'])
            )
            if len(dims) > 2:
                center_slices = center_slices + (
                    slice(border_pixels.get('z_top', 0), dims[2]-border_pixels.get('z_bottom', 0)),
                )
        else:
            center_slices = tuple(slice(border_pixels, dim-border_pixels) for dim in dims)

        valid_mask_2d[center_slices] = True
        valid_mask = valid_mask_2d.ravel(order="F")

    # check size of add_to_movie
    if isinstance(add_to_movie, np.ndarray):
        if add_to_movie.size == valid_mask.sum():
            # for just the center (or arbitrary masked pixels) - fill other pixels with zeros
            add_to_movie_in = add_to_movie
            add_to_movie = np.zeros(valid_mask.size, dtype=np.float32)
            add_to_movie[valid_mask] = add_to_movie_in.ravel(order='F')
        
        elif add_to_movie.size == valid_mask.size:  # for full frame
            add_to_movie = add_to_movie.ravel(order='F')
        elif add_to_movie.size == 1:
            add_to_movie = add_to_movie.item()
        else:
            raise ValueError('add_to_movie must be a scalar or have size equal to movie frame (with or without borders removed)')

    # make filter, if needed
    if highpass_cutoff > 0:
        # compute frequency relative to Nyquist
        nyq = fr / 2
        highpass_cutoff_nyq = highpass_cutoff / nyq
        filter_sos = scipy.signal.butter(highpass_order, highpass_cutoff_nyq, btype="highpass", output="sos")
    elif highpass_cutoff == 0:
        filter_sos = None
    else:
        raise ValueError("Negative or invalid value for highpass_cutoff is not allowed")

    # parallel load/save call
    save_c_order_mmap_in_chunks(
        movie_path, dview, var_name_hdf5, output_path, byte_offset,
         valid_mask, add_to_movie, filter_sos, highpass_padtype, highpass_padlen
    )

    # clean up
    del big_mov
    return output_path


def _make_chunk_projections_kernel(
    Yr_chunk: np.ndarray, _pixel_slice: slice, proj_type: str, ignore_nan=False
) -> np.ndarray:
    if hasattr(scipy.stats, proj_type):
        return getattr(scipy.stats, proj_type)(
            Yr_chunk, axis=1, nan_policy="omit" if ignore_nan else "propagate"
        )

    if hasattr(np, proj_type):
        if ignore_nan:
            if hasattr(np, "nan" + proj_type):
                proj_type = "nan" + proj_type
            else:
                logging.warning(
                    f"NaN-ignoring version of {proj_type} function does not exist; not ignoring NaNs"
                )
        return getattr(np, proj_type)(Yr_chunk, axis=1)

    raise NotImplementedError(f"Projection type '{proj_type}' not implemented")


make_chunk_projections = ColumnMappingFunction(_make_chunk_projections_kernel, lazy=True)


def make_projection_parallel(
    movie_path: str,
    proj_type: str,
    dview: Optional[Cluster],
    ignore_nan=False,
    var_name_hdf5="mov",
) -> np.ndarray:
    """
    Compute projection in chunks that are small enough to fit in memory
    movie_path: path to movie that can be memory-mapped using caiman.load
    """
    dims, _ = get_file_size(movie_path, var_name_hdf5=var_name_hdf5)
    chunk_projs = make_chunk_projections(
        movie_path, dview, var_name_hdf5, proj_type, ignore_nan
    )
    p_img_flat = np.concatenate(list(chunk_projs), axis=0)
    return np.reshape(p_img_flat, dims, order="F")


def save_projections_parallel(
    uuid,
    movie_path: Union[str, Path],
    output_dir: Path,
    dview: Optional[Cluster],
    var_name_hdf5="mov",
) -> dict[str, Path]:
    proj_paths = dict()
    for proj_type in ["mean", "std", "max"]:
        p_img = make_projection_parallel(
            str(movie_path),
            proj_type,
            dview=dview,
            ignore_nan=True,
            var_name_hdf5=var_name_hdf5,
        )
        proj_paths[proj_type] = output_dir.joinpath(
            f"{uuid}_{proj_type}_projection.npy"
        )
        np.save(str(proj_paths[proj_type]), p_img)
    return proj_paths


ChunkDims = tuple[slice, slice]
ChunkSpec = tuple[ChunkDims, ChunkDims, ChunkDims]  # input, output, patch subinds


def make_correlation_parallel(
    movie_path: Union[str, Path], dview: Optional[Cluster]
) -> np.ndarray:
    """
    Compute local correlations in chunks that are small enough to fit in memory
    movie_path: path to movie that can be memory-mapped using caiman.load
    """
    dims, T = get_file_size(movie_path)
    assert isinstance(T, int)  # non-type-stable interface...

    # use n_pixels_per_process from CNMF to avoid running out of memory
    chunk_size = estimate_n_pixels_per_process(get_n_processes(dview), T, dims)
    patches = make_correlation_patches(dims, chunk_size)

    # do correlation calculation in parallel
    args = [(str(movie_path), p[0]) for p in patches]
    if dview is None:
        map_fn = map
    elif isinstance(dview, Pool):
        map_fn = dview.map
    else:
        map_fn = dview.map_sync

    patch_corrs = map_fn(chunk_correlation_helper, args)
    output_img = np.empty(dims, dtype=np.float32)
    for (_, output_coords, subinds), patch_corr in zip(patches, patch_corrs):
        output_img[output_coords] = patch_corr[subinds]

    return output_img


def save_correlation_parallel(
    uuid, movie_path: Union[str, Path], output_dir: Path, dview: Optional[Cluster]
) -> Path:
    """Compute and save local correlations in chunks that are small enough to fit in memory"""
    corr_img = make_correlation_parallel(movie_path, dview)
    corr_img_path = output_dir.joinpath(f"{uuid}_cn.npy")
    np.save(str(corr_img_path), corr_img, allow_pickle=False)
    return corr_img_path


def chunk_correlation_helper(args: tuple[str, ChunkDims]) -> np.ndarray:
    movie_path, dims_input = args
    mov = cm.load(
        movie_path,
        subindices=fix_multid_subindices(movie_path, (slice(None),) + dims_input),
    )
    return local_correlations(mov, swap_dim=False)


def make_correlation_patches(dims: tuple[int, ...], chunk_size: int) -> list[ChunkSpec]:
    """
    Compute dimensions for dividing movie (ideally C-order) into patches for correlation calculation.
    Overlap = 2 to avoid edge effects except on the edge.
    Each entry of the returned list contains 3 (Y, X) tuples of slices:
    - input coordinates (for getting sub-movie to compute correlation on)
    - output coordinates (for assigning result to full correlation image, excludes inner borders)
    - patch sub-indices (to index result for assignment to output)
    """
    window_size = math.floor(math.sqrt(chunk_size))

    # first get patch starts and sizes for each dimension
    patch_coords_y = make_correlation_patches_for_dim(dims[0], window_size)
    patch_coords_x = make_correlation_patches_for_dim(dims[1], window_size)
    return [
        ((input_y, input_x), (output_y, output_x), (subind_y, subind_x))
        for input_y, output_y, subind_y in patch_coords_y
        for input_x, output_x, subind_x in patch_coords_x
    ]


def make_correlation_patches_for_dim(
    dim: int, window_size: int
) -> list[tuple[slice, slice, slice]]:
    """
    Like make_correlation_patches but for just one dimension
    """
    overlap = 2  # so that edge pixel in one patch is a non-edge pixel in the next
    window_size = max(window_size, overlap + 1)
    stride = window_size - overlap

    patch_starts = range(
        0, dim - overlap, stride
    )  # last <overlap> pixels are covered by last window
    patch_ends = [start + window_size for start in patch_starts[:-1]] + [dim]
    patch_coords: list[tuple[slice, slice, slice]] = []

    for start, end in zip(patch_starts, patch_ends):
        is_first = start == patch_starts[0]
        is_last = start == patch_starts[-1]
        patch_coords.append(
            (
                slice(start, end),
                slice(start if is_first else start + 1, end if is_last else end - 1),
                slice(0 if is_first else 1, None if is_last else -1),
            )
        )

    return patch_coords
