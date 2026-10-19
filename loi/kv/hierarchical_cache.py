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
        # 换出/回读计数：判断 swap 是否值得，必须知道被换出的块后来有没有被读回来。
        # 只有命中率是不够的 —— 一个块可能被换出后再也没人碰，这次搬迁就是纯开销。
        #
        # 两种口径，用途不同：
        #   swapped_out / revived       —— **事件**计数，反映搬迁次数（下层的往返也要算）
        #   _evicted_keys / _refetched_keys —— **块身份**口径，回答审稿人真正会问的那个
        #       问题："被挤出 GPU 的块里，有多少后来再也没被读回？"
        # 分层的复用率会被逐级下沉稀释（块 GPU→CPU→磁盘，从磁盘读回时不进 revived["cpu"]），
        # 因此结论必须看按块身份的 overall 复用率。
        self.swapped_out = {"gpu": 0, "cpu": 0}
        self.revived = {"cpu": 0, "disk": 0}
        self._evicted_keys: set[str] = set()
        self._refetched_keys: set[str] = set()

    # ---------- 写入 ----------
    def _cascade(self, deeper: list, src_tier: str) -> list:
        """把 src_tier 逐出的块向下迁移一级，统计换出数，返回落到磁盘的块。

        src_tier == "gpu"  -> 迁到 CPU（计为 gpu 换出）
        src_tier == "cpu"  -> 迁到 磁盘（计为 cpu 换出）
        """
        if src_tier == "gpu":
            self.swapped_out["gpu"] += len(deeper)
            self._evicted_keys.update(b.key for b in deeper)
            deeper2 = []
            for b in deeper:
                b.tier = "cpu"
                deeper2.extend(self.cpu.put(b))
            return self._cascade(deeper2, "cpu")
        self.swapped_out["cpu"] += len(deeper)
        to_disk = []
        for db in deeper:
            db.tier = "disk"
            to_disk.append(db)
            overflow = self.disk.put(db)
            for ob in overflow:
                self.dropped_mb += ob.size_mb   # 三级都装不下 → 丢弃
        return to_disk

    def store(self, block: KVBlock) -> list:
        """从 GPU 层开始存储，溢出自动向下一级迁移。返回最终落到磁盘的块。"""
        block.tier = "gpu"
        return self._cascade(self.gpu.put(block), "gpu")

    # ---------- 读取 ----------
    def _promote_to_gpu(self, block: KVBlock) -> None:
        """把命中的块回填 GPU，级联的逐出照常向下迁移（修复 2）。"""
        block.tier = "gpu"
        self._cascade(self.gpu.put(block), "gpu")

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
                self.revived[tier_name] += 1     # 被换出后又真的读回来了
                self._refetched_keys.add(key)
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

    def reuse_rate(self) -> float | None:
        """**按块身份**的复用率：被挤出 GPU 的块里，后来被读回的占比。

        这是 swap 策略的唯一经济性依据：换出后大量不回读，搬迁就是纯负优化。
        None 表示没有块被挤出过（无定义，不是 0）。

        注意别用"分层"口径去算这个数：块会 GPU→CPU→磁盘逐级下沉，从磁盘读回时
        并不计入 revived["cpu"]，按层相除会得到被稀释甚至非单调的结果。
        """
        if not self._evicted_keys:
            return None
        return len(self._refetched_keys & self._evicted_keys) / len(self._evicted_keys)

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
            "swapped_out": dict(self.swapped_out),
            "revived": dict(self.revived),
            "distinct_evicted": len(self._evicted_keys),
            "distinct_refetched": len(self._refetched_keys & self._evicted_keys),
            "reuse_rate": (None if self.reuse_rate() is None
                           else round(self.reuse_rate(), 3)),
        }
