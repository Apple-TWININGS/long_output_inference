"""
hierarchical_cache.py — GPU → CPU → 磁盘 三级 KV cache。

长请求 KV 占用大且生命周期长，单靠 GPU 显存容易打满。
本模块实现三级缓存：GPU（最快/最小）→ CPU（较大）→ 磁盘（最大/最慢），
按 LRU 逐出：GPU 满时 offload 到 CPU，CPU 满时 offload 到磁盘。

修复的三个缺陷：
  1. `_Tier.put` 对已存在的 key 会**重复累加** used 尺寸 → 容量被虚高占用，
     逐出时机提前、统计值失真；
  2. `fetch()` 的文档写着"命中后回填到 GPU"，实现却只是 `return b`，
     被访问的块永远留在低速层 → LRU 的"最近使用"语义完全失效；
  3. 磁盘层根本不存在，`store()` 返回的 to_disk 块直接从统计里消失，
     所谓"三级"实际只有两级。
"""

from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class KVBlock:
    key: str
    size_mb: float = 16.0
    tier: str = "gpu"   # gpu | cpu | disk


class _Tier(OrderedDict):
    """LRU 容量层：超出容量时从最久未使用的一端逐出。"""

    def __init__(self, capacity_mb: float, name: str = ""):
        super().__init__()
        self.capacity = float(capacity_mb)
        self.name = name
        self.used = 0.0

    def put(self, block: KVBlock) -> list:
        """插入 block，返回被逐出（向下一级迁移）的块列表。"""
        if block.key in self:
            # 修复 1：同 key 重入必须先扣掉旧尺寸，否则 used 会重复累加
            self.used -= self[block.key].size_mb
            del self[block.key]
        self[block.key] = block
        self.used += block.size_mb

        evicted = []
        while self.used > self.capacity and self:
            _, b = self.popitem(last=False)   # 最久未使用
            self.used -= b.size_mb
            evicted.append(b)
        return evicted

    def get(self, key: str) -> KVBlock | None:
        """命中即刷新 LRU 位置（move_to_end）。"""
        if key in self:
            b = self.pop(key)
            self[key] = b
            return b
        return None


class HierarchicalCache:
    def __init__(self, gpu_mb: float = 24000, cpu_mb: float = 131072,
                 disk_mb: float = 1048576, disk_path: str = "/tmp/kv_disk"):
        self.gpu = _Tier(gpu_mb, "gpu")
        self.cpu = _Tier(cpu_mb, "cpu")
        self.disk = _Tier(disk_mb, "disk")     # 修复 3：补上第三级
        self.disk_path = disk_path
        self.hits = {"gpu": 0, "cpu": 0, "disk": 0}
        self.misses = 0
        self.dropped_mb = 0.0                  # 连磁盘都放不下、被丢弃的量

    # ---------- 写入 ----------
    def store(self, block: KVBlock) -> list:
        """从 GPU 层开始存储，溢出自动向下一级迁移。返回最终落到磁盘的块。"""
        block.tier = "gpu"
        to_disk = []
        deeper = self.gpu.put(block)
        for b in deeper:
            b.tier = "cpu"
            deeper2 = self.cpu.put(b)
            for db in deeper2:
                db.tier = "disk"
                to_disk.append(db)
                overflow = self.disk.put(db)
                for ob in overflow:
                    self.dropped_mb += ob.size_mb   # 三级都装不下 → 丢弃
        return to_disk

    # ---------- 读取 ----------
    def _promote_to_gpu(self, block: KVBlock) -> None:
        """把命中的块回填 GPU，级联的逐出照常向下迁移（修复 2）。"""
        block.tier = "gpu"
        deeper = self.gpu.put(block)
        for b in deeper:
            b.tier = "cpu"
            deeper2 = self.cpu.put(b)
            for db in deeper2:
                db.tier = "disk"
                overflow = self.disk.put(db)
                for ob in overflow:
                    self.dropped_mb += ob.size_mb

    def fetch(self, key: str) -> KVBlock | None:
        """按 GPU→CPU→磁盘 查找；命中后把块**回填到 GPU**（LRU 语义）。"""
        b = self.gpu.get(key)
        if b is not None:
            self.hits["gpu"] += 1
            return b
        for tier_name in ("cpu", "disk"):
            b = getattr(self, tier_name).get(key)
            if b is not None:
                self.hits[tier_name] += 1
                self._promote_to_gpu(b)
                return b
        self.misses += 1
        return None

    # ---------- 观测 ----------
    def total_hits(self) -> int:
        return sum(self.hits.values())

    def hit_rate(self) -> float:
        total = self.total_hits() + self.misses
        return (self.total_hits() / total) if total else 0.0

    def stats(self) -> dict:
        return {
            "gpu_used_mb": round(self.gpu.used, 1),
            "cpu_used_mb": round(self.cpu.used, 1),
            "disk_used_mb": round(self.disk.used, 1),
            "gpu_blocks": len(self.gpu),
            "cpu_blocks": len(self.cpu),
            "disk_blocks": len(self.disk),
            "hits": dict(self.hits),
            "misses": self.misses,
            "hit_rate": round(self.hit_rate(), 3),
            "dropped_mb": round(self.dropped_mb, 1),
        }
