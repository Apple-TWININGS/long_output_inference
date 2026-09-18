"""
block_recycling.py — 分页回收与碎片整理。

对接 vLLM 风格的分页 KV（PagedAttention）：把 KV 切成固定 block，
请求结束时回收其 block 回空闲池；定期合并连续空闲块以减少碎片。

修复：原 `defrag()` 声称"将已分配的 block 向前压缩"，实际只把
`blocks` 的 free 标记全部重置后再标一遍，**没有任何压缩动作**，
返回的 moved 也只是个孤立计数，调用方拿到它也不知道该改哪张块表。
现在 `defrag()` 真正执行元数据压缩，并返回 `{旧 bid: 新 bid}` 映射
（真实实现还需按该映射拷贝 KV 数据）。
"""

from dataclasses import dataclass


@dataclass
class Block:
    bid: int
    free: bool = True


class BlockRecycler:
    def __init__(self, n_blocks: int = 4096):
        self.blocks: list[Block] = [Block(bid=i) for i in range(n_blocks)]
        self._free_list: list[int] = list(range(n_blocks))

    def alloc(self, n: int) -> list[int]:
        if len(self._free_list) < n:
            return []  # 不足
        got = self._free_list[:n]
        self._free_list = self._free_list[n:]
        for b in got:
            self.blocks[b].free = False
        return got

    def free(self, bids: list[int]):
        for b in bids:
            if not self.blocks[b].free:
                self.blocks[b].free = True
                self._free_list.append(b)

    def defrag(self) -> dict:
        """
        碎片整理：把在用 block 压缩到数组前部，空闲 block 连续排在尾部。

        返回 `{old_bid: new_bid}`，只包含**真正被移动**的块；调用方必须按
        该映射更新自己的块表（真实实现还要按映射拷贝 KV 数据，这里只重排元数据）。

        原实现返回的是"有多少块的旧 bid 不等于其压缩后下标"，是个孤立计数，
        既没压缩也没告诉调用方怎么改块表 —— 等于什么都没做。
        """
        live = sorted(b.bid for b in self.blocks if not b.free)
        n_live = len(live)
        mapping = {old: new for new, old in enumerate(live) if old != new}

        for b in self.blocks:
            b.free = True
        for new in range(n_live):
            self.blocks[new].free = False
        self._free_list = list(range(n_live, len(self.blocks)))
        return mapping

    def fragmentation(self) -> float:
        """外部碎片度 = 1 - 最长连续空闲段 / 空闲块总数（0 = 空闲块完全连续）。"""
        free = [b.bid for b in self.blocks if b.free]
        if not free:
            return 0.0
        longest = cur = 1
        for prev, bid in zip(free, free[1:]):
            cur = cur + 1 if bid == prev + 1 else 1
            longest = max(longest, cur)
        return round(1.0 - longest / len(free), 4)

    def stats(self) -> dict:
        free = sum(1 for b in self.blocks if b.free)
        return {"total": len(self.blocks), "free": free,
                "used": len(self.blocks) - free,
                "fragmentation": round(self.fragmentation(), 4)}
