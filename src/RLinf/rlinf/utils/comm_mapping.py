# Modified for Rubrics4VLA; derived from RLinf. See UPSTREAM.md.
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ActorShardRoute:
    """A deterministic env/stage -> actor virtual shard mapping."""

    env_rank: int
    stage_id: int
    source_id: int
    split_idx: int
    shard_id: int
    actor_rank: int
    split_size: int
    local_begin: int
    local_end: int


class CommMapper:
    """Communication mapping helpers with batch sharding among two worker groups that require fixed rank pairing in communications.

    For example, env and rollout should always use the same rank pair for communications.
    """

    @staticmethod
    def build_channel_key(src_rank: int, dst_rank: int, extra: str) -> str:
        """Build a canonical point-to-point channel key."""
        return f"{src_rank}_{dst_rank}_{extra}"

    @staticmethod
    def get_actor_shard_routes(
        total_batch_size: int,
        env_world_size: int,
        actor_world_size: int,
        stage_num: int,
        *,
        env_rank: int | None = None,
        stage_id: int | None = None,
        actor_rank: int | None = None,
    ) -> list[ActorShardRoute]:
        """Build deterministic virtual shards shared by env trajectory and rubrics payloads.

        The source side is the cartesian product of env ranks and pipeline stages.
        Each source is split into ``lcm(source_count, actor_world_size) / source_count``
        equally sized virtual shards, and each actor owns a contiguous range of the
        virtual shard ids. This mirrors the existing ``compute_split_num`` topology
        while making the routing explicit and reusable.
        """
        assert total_batch_size > 0, f"{total_batch_size=} must be positive."
        assert env_world_size > 0, f"{env_world_size=} must be positive."
        assert actor_world_size > 0, f"{actor_world_size=} must be positive."
        assert stage_num > 0, f"{stage_num=} must be positive."

        source_count = env_world_size * stage_num
        assert total_batch_size % source_count == 0, (
            f"total_batch_size ({total_batch_size}) must be divisible by "
            f"source_count ({source_count})."
        )
        assert total_batch_size % actor_world_size == 0, (
            f"total_batch_size ({total_batch_size}) must be divisible by "
            f"actor_world_size ({actor_world_size})."
        )

        lcm_count = math.lcm(source_count, actor_world_size)
        assert total_batch_size % lcm_count == 0, (
            f"total_batch_size ({total_batch_size}) must be divisible by "
            f"lcm(source_count, actor_world_size) ({lcm_count})."
        )

        actor_split_num = lcm_count // source_count
        splits_per_actor = lcm_count // actor_world_size
        shard_batch_size = total_batch_size // lcm_count

        if env_rank is not None:
            assert 0 <= env_rank < env_world_size, (
                f"env_rank ({env_rank}) must be in [0, {env_world_size})."
            )
        if stage_id is not None:
            assert 0 <= stage_id < stage_num, (
                f"stage_id ({stage_id}) must be in [0, {stage_num})."
            )
        if actor_rank is not None:
            assert 0 <= actor_rank < actor_world_size, (
                f"actor_rank ({actor_rank}) must be in [0, {actor_world_size})."
            )

        routes: list[ActorShardRoute] = []
        for source_id in range(source_count):
            route_env_rank = source_id // stage_num
            route_stage_id = source_id % stage_num
            if env_rank is not None and route_env_rank != env_rank:
                continue
            if stage_id is not None and route_stage_id != stage_id:
                continue

            for split_idx in range(actor_split_num):
                shard_id = source_id * actor_split_num + split_idx
                route_actor_rank = shard_id // splits_per_actor
                if actor_rank is not None and route_actor_rank != actor_rank:
                    continue

                local_begin = split_idx * shard_batch_size
                local_end = local_begin + shard_batch_size
                routes.append(
                    ActorShardRoute(
                        env_rank=route_env_rank,
                        stage_id=route_stage_id,
                        source_id=source_id,
                        split_idx=split_idx,
                        shard_id=shard_id,
                        actor_rank=route_actor_rank,
                        split_size=shard_batch_size,
                        local_begin=local_begin,
                        local_end=local_end,
                    )
                )

        routes.sort(key=lambda route: route.shard_id)
        return routes

    @staticmethod
    def get_dst_ranks(
        batch_size: int, src_world_size: int, dst_world_size: int, src_rank: int
    ) -> list[tuple[int, int]]:
        """Compute destination ranks and transfer sizes for one source rank."""
        assert batch_size % src_world_size == 0, (
            f"batch_size ({batch_size}) must be divisible by src_world_size ({src_world_size})."
        )
        assert batch_size % dst_world_size == 0, (
            f"batch_size ({batch_size}) must be divisible by dst_world_size ({dst_world_size})."
        )
        assert 0 <= src_rank < src_world_size, (
            f"src_rank ({src_rank}) must be in [0, {src_world_size})."
        )

        batch_size_per_src_rank = batch_size // src_world_size
        batch_size_per_dst_rank = batch_size // dst_world_size

        dst_ranks_and_sizes: list[tuple[int, int]] = []
        batch_begin = src_rank * batch_size_per_src_rank
        batch_end = (src_rank + 1) * batch_size_per_src_rank
        while batch_begin < batch_end:
            dst_rank = batch_begin // batch_size_per_dst_rank
            dst_batch_begin = dst_rank * batch_size_per_dst_rank
            dst_remaining = batch_size_per_dst_rank - (batch_begin - dst_batch_begin)
            src_remaining = batch_end - batch_begin
            dst_size = min(dst_remaining, src_remaining)
            dst_ranks_and_sizes.append((dst_rank, dst_size))
            batch_begin += dst_size
        return dst_ranks_and_sizes

    @staticmethod
    def get_src_ranks(
        batch_size: int, src_world_size: int, dst_world_size: int, dst_rank: int
    ) -> list[tuple[int, int]]:
        """Compute source ranks/sizes for one destination rank."""
        assert batch_size % src_world_size == 0, (
            f"batch_size ({batch_size}) must be divisible by src_world_size ({src_world_size})."
        )
        assert batch_size % dst_world_size == 0, (
            f"batch_size ({batch_size}) must be divisible by dst_world_size ({dst_world_size})."
        )
        assert 0 <= dst_rank < dst_world_size, (
            f"dst_rank ({dst_rank}) must be in [0, {dst_world_size})."
        )

        src_ranks_and_sizes: list[tuple[int, int]] = []
        for src_rank in range(src_world_size):
            dst_ranks_and_sizes = CommMapper.get_dst_ranks(
                batch_size=batch_size,
                src_world_size=src_world_size,
                dst_world_size=dst_world_size,
                src_rank=src_rank,
            )
            for mapped_dst_rank, size in dst_ranks_and_sizes:
                if mapped_dst_rank == dst_rank:
                    src_ranks_and_sizes.append((src_rank, size))

        expected_size = batch_size // dst_world_size
        actual_size = sum(size for _, size in src_ranks_and_sizes)
        assert actual_size == expected_size, (
            f"Expected receive size {expected_size} for destination rank {dst_rank}, "
            f"got {actual_size} from mappings {src_ranks_and_sizes}."
        )
        return src_ranks_and_sizes
