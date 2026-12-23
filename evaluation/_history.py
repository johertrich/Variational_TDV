"""Optional per-iteration diagnostics shared by the reconstruction solvers."""

from time import perf_counter

import torch


class IterationHistory:
    """Record elapsed seconds and per-sample values without syncing CUDA every iteration."""

    def __init__(self, x):
        self.rows = []
        self.stream = torch.cuda.current_stream(x.device) if x.is_cuda else None
        self.start = self._timestamp()

    def _timestamp(self):
        if self.stream is None:
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def __call__(self, indices, objective, stopping_criterion):
        self.rows.append((
            self._timestamp(), indices.detach().clone(),
            objective.detach().reshape(-1).clone(),
            stopping_criterion.detach().reshape(-1).clone(),
        ))

    def stats(self):
        if self.stream is not None and self.rows:
            self.rows[-1][0].synchronize()
        return [
            {
                "iteration": i,
                "time": (self.start.elapsed_time(stamp) / 1000
                         if self.stream is not None else stamp - self.start),
                "sample_indices": indices.cpu(),
                "objective": objective.cpu(),
                "stopping_criterion": stopping_criterion.cpu(),
            }
            for i, (stamp, indices, objective, stopping_criterion)
            in enumerate(self.rows, 1)
        ]