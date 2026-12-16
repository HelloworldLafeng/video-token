"""Incremental execution of the pinned FluxMem prefill algorithm on OneVision grids."""
from collections import deque

import torch
import torch.nn.functional as F

from upstream import CELLS, MID, SHORT, SIDE, THRESHOLD


def policy(cls):
    # Sentinels only delimit visual positions in the batch equivalence test.
    algo = cls(vision_start_token_id=1, vision_end_token_id=2, short_term_frames=SHORT,
               mid_term_frames=MID, direct_drop_sim_threshold=THRESHOLD)
    algo.temporal_patch_size = 1  # OneVision produces one grid per sampled frame.
    return algo


class StreamMemory:
    """Each frame ages once. At each transition use the upstream numerical routines unchanged."""

    def __init__(self, cls):
        self.algo = policy(cls)
        self.short, self.mid, self.long = deque(), deque(), []
        self.seen = 0

    def _layout(self, device):
        # Reuse local addresses: [query grid, neighboring grid] for both directions.
        rows = torch.arange(CELLS * 2, device=device)
        self.h, self.w = (rows // SIDE) % SIDE, rows % SIDE
        _, self.ids, self.grids = self.algo._frame_grids(rows, rows // CELLS, self.h, self.w, (SIDE, SIDE))
        self.offsets = self.algo._neighbor_offsets(device, include_center=True)

    def append(self, batch):
        if batch.ndim != 3 or batch.shape[1] != CELLS:
            raise ValueError(f"Expected [frames,196,dim], got {tuple(batch.shape)}")
        if not self.seen:
            self._layout(batch.device)
        for x in batch.unbind(0):
            unit = F.normalize(x, p=2, dim=1, eps=1e-8)
            if self.short:
                previous = self.short[-1][2]
                _, _, dist, _ = self.algo._max_sim_against_frames(
                    self.ids[0], [1], self.h, self.w, self.grids, torch.cat((unit, previous)), self.offsets)
            else:
                dist = x.new_full((CELLS,), -1.)
            self.short.append((self.seen, x.clone(), unit, dist))
            self.seen += 1
            if len(self.short) > SHORT:
                self._promote()
            if len(self.mid) > MID:
                self._merge()

    def _promote(self):
        index, x, unit, prior = self.short.popleft()
        keep = torch.zeros(CELLS, dtype=torch.bool, device=x.device)
        self.algo._apply_adjacent_pruning(
            frame_id=0, buffer_frames=[1], frame_to_indices=self.ids, frame_grids=self.grids,
            height_ids=self.h, width_ids=self.w, hidden_norm=torch.cat((unit, self.short[0][2])),
            pair_distance_cache=prior, keep_mask=keep, pair_distance_threshold=None, offsets_3x3=self.offsets)
        ids = keep.nonzero(as_tuple=True)[0]
        # Count an entirely pruned frame toward the mid-term horizon too.
        self.mid.append((index, x[ids], ids))

    def _merge(self):
        index, x, cells = self.mid.popleft()
        # The upstream graph uses only surviving cells, with their original coordinates.
        if len(cells) > 1:
            keep = torch.ones_like(cells, dtype=torch.bool)
            self.algo._long_term_memory_merge_per_frames(
                batch_index=0, long_frames={0}, visual_indices=self.ids[0][:len(cells)],
                time_ids=torch.zeros_like(cells), height_ids=self.h[cells], width_ids=self.w[cells],
                hidden_states=x[None], keep_mask=keep, grid_hw=(SIDE, SIDE))
            x, cells = x[keep], cells[keep]
        self.long.append((index, x, cells))

    def read(self):
        dense = [(i, x, self.ids[0]) for i, x, _, _ in self.short]
        groups = (self.long, self.mid, dense)
        sizes = [sum(len(x) for _, x, _ in group) for group in groups]
        visual = torch.cat([x for group in groups for _, x, _ in group])
        return visual, dict(long_tokens=sizes[0], mid_tokens=sizes[1], short_tokens=sizes[2],
                            visual_tokens=len(visual))
