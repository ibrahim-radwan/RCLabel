"""Worker processes."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def processes(count=8):
    """New processes instead of copies: a copy made after a GPU step can wait forever for a lock."""
    return ProcessPoolExecutor(count, mp_context=get_context("spawn"))
