"""Load RAFT once and return RGB, uint8 optical flow maps."""
from argparse import Namespace
import sys
from time import perf_counter

import numpy as np
import torch

from .paths import ROOT, RAFT_WEIGHTS


class FlowEstimator:
    def __init__(self, weights=RAFT_WEIGHTS, device="cuda:0", iters=20, batch_size=32):
        # Vendored Raft lives at the repository root.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from Raft.core.raft import RAFT
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        if iters < 1 or batch_size < 1:
            raise ValueError("RAFT iterations and flow batch size must be positive")
        self.iters = iters
        self.batch_size = self.effective_batch_size = batch_size
        self.last_stats = {}
        args = Namespace(small=False, mixed_precision=False, alternate_corr=False, dropout=0)
        self.model = RAFT(args)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, first, second):
        from Raft.core.utils.flow_viz import flow_to_image
        flow = self._predict(self._to_tensor(first[None]), self._to_tensor(second[None]))
        flow = flow[0].permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(flow).all():
            raise ValueError("RAFT produced nonfinite optical flow")
        return flow_to_image(flow)

    def _to_tensor(self, frames):
        return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).to(
            self.device, dtype=torch.float32).contiguous()

    def _predict(self, first_tensor, second_tensor):
        from Raft.core.utils.utils import InputPadder
        padder = InputPadder(first_tensor.shape)
        first_tensor, second_tensor = padder.pad(first_tensor, second_tensor)
        _, flow = self.model(first_tensor, second_tensor, iters=self.iters, test_mode=True)
        return padder.unpad(flow)

    @torch.inference_mode()
    def sequence(self, frames):
        from Raft.core.utils.flow_viz import flow_to_image
        frames = np.asarray(frames)
        if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 2:
            raise ValueError("Optical flow requires at least two RGB frames")
        started = perf_counter()
        # Upload each frame once. Overlapping views form exactly (f0,f1),
        # (f1,f2), ...; batching never changes temporal adjacency.
        tensors = self._to_tensor(frames)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        total = len(frames) - 1
        result = np.empty((total, *frames.shape[1:]), dtype=np.uint8)
        start, largest_batch = 0, 0
        while start < total:
            stop = min(start + self.effective_batch_size, total)
            retry = False
            try:
                flow = self._predict(tensors[start:stop], tensors[start+1:stop+1])
                flow_cpu = flow.permute(0, 2, 3, 1).cpu().numpy()
                del flow
            except torch.cuda.OutOfMemoryError:
                if stop - start <= 1:
                    raise
                self.effective_batch_size = max(1, (stop - start) // 2)
                retry = True
            if retry:
                # The exception scope has ended, releasing temporary tensors.
                torch.cuda.empty_cache()
                print(f"  RAFT OOM: retrying same pairs with batch={self.effective_batch_size}", flush=True)
                continue
            if not np.isfinite(flow_cpu).all():
                raise ValueError("RAFT produced nonfinite optical flow")
            # Preserve the original per-pair color normalization.
            for offset, field in enumerate(flow_cpu):
                result[start + offset] = flow_to_image(field)
            largest_batch = max(largest_batch, stop - start)
            print(f"  RAFT flow {stop}/{total} (batch={stop-start})", flush=True)
            start = stop
        elapsed = perf_counter() - started
        self.last_stats = {"pairs": total, "requested_batch_size": self.batch_size,
                           "largest_batch": largest_batch, "seconds": elapsed,
                           "pairs_per_second": total / elapsed}
        if self.device.type == "cuda":
            self.last_stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
            self.last_stats["peak_reserved_gib"] = torch.cuda.max_memory_reserved(self.device) / 2**30
        memory = (f"; peak allocated={self.last_stats['peak_allocated_gib']:.2f}GiB"
                  if self.device.type == "cuda" else "")
        print(f"  RAFT {total/elapsed:.2f} pairs/s; {elapsed:.2f}s{memory}", flush=True)
        return result
