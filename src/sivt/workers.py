"""Spawn independent GPU workers and stop peers if a worker fails."""
import multiprocessing as mp
import time


def run_workers(target, arguments):
    if len(arguments) == 1:
        target(*arguments[0])
        return
    context = mp.get_context("spawn")
    processes = [context.Process(target=target, args=args) for args in arguments]
    try:
        for process in processes:
            process.start()
        while any(process.is_alive() for process in processes):
            failed = [p for p in processes if p.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError(f"Worker failed: pid={failed[0].pid}, exit={failed[0].exitcode}")
            time.sleep(0.1)
        for process in processes:
            process.join()
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError("A worker failed; inspect the worker traceback above")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join(timeout=10)
                if process.is_alive():
                    process.kill()
                    process.join()
