"""
tests/test_no_request_loss.py — 回归测试：调度器绝不能静默丢弃请求。

历史缺陷：v2/v3 在 KV 准入失败时执行 `self.waiting.pop(0)` 跳过该候选，
被弹出的请求**从等待队列里彻底消失**——既不在 waiting、也不在 running、
更不会被统计，表现为"实验提前收工、部分请求永远没有结果"。
而且因为驱动循环 `while (s.waiting or s.running)` 会直接退出，
这种错误不会报错，只会让结果悄悄变好看。
"""

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_sched = importlib.import_module("loi.scheduler")
_sim = importlib.import_module("loi.scheduler.simulator")

Request = _sched.Request

KV_BLOCKS = 1024
HEADROOM = 256          # v2 起的准入水位线 = 1024 - 256 = 768
# input_len=16384 → kv_blocks=(16384+15)//16+1 = 1026 > 768：永远无法通过准入
# 这正是"排在最前面但进不来"的候选，旧代码会把它直接 pop 掉。
HUGE_INPUT = 16384


def _make(cls):
    try:
        return cls(max_batch_size=4, max_kv_blocks=KV_BLOCKS, kv_headroom=HEADROOM)
    except TypeError:
        return cls(max_batch_size=4, max_kv_blocks=KV_BLOCKS)


def test_oversized_request_is_not_dropped():
    for cls in (_sched.LongOutputAwareScheduler, _sched.AgingPriorityScheduler,
                _sched.DynamicBatchScheduler):
        s = _make(cls)
        huge = Request(rid="huge", input_len=HUGE_INPUT, max_output_len=8192)
        normals = [Request(rid=f"n-{i}", input_len=512, max_output_len=256)
                   for i in range(3)]
        reqs = [huge] + normals
        res = _sim.run(s, reqs, [0] * len(reqs), max_steps=5_000, name=cls.__name__)

        # 正常请求必须跑完
        assert all(r.finished_at is not None for r in normals), \
            f"{cls.__name__}: 正常请求未完成"
        # 超大请求进不来是合理的（KV 装不下），但必须还在队列里，不能被静默丢弃
        assert huge.finished_at is None
        still_tracked = (huge in s.waiting or huge in s.running
                         or huge in getattr(s, "low_priority", []))
        assert still_tracked, \
            f"{cls.__name__}: 超大请求被静默丢弃（既不 waiting 也不 running）"
        assert huge.rid in res.unfinished, \
            f"{cls.__name__}: 未完成请求没有被如实统计"
    print("[PASS] test_oversized_request_is_not_dropped — 进不来的请求仍在队列中，未被丢弃")


def test_driver_reports_unfinished_instead_of_hanging():
    """存在无法完成的请求时，驱动必须在上限处停下并如实报告，而不是死循环。"""
    s = _make(_sched.LongOutputAwareScheduler)
    huge = Request(rid="huge", input_len=HUGE_INPUT, max_output_len=8192)
    res = _sim.run(s, [huge], [0], max_steps=1_000, name="cap")
    assert res.steps == 1_000, "未在上限处停下"
    assert res.completed == 0 and res.unfinished == ["huge"]
    print("[PASS] test_driver_reports_unfinished_instead_of_hanging")


def test_percentile_is_nearest_rank():
    """P99 口径：最近秩。旧实现 int(n*0.99) 在 n=16 时取到最大值（≈P100）。"""
    vals = list(range(1, 101))          # 1..100
    assert _sim.percentile(vals, 50) == 50
    assert _sim.percentile(vals, 99) == 99
    assert _sim.percentile(vals, 100) == 100
    assert _sim.percentile([], 99) == 0.0
    assert _sim.percentile([7.0], 99) == 7.0
    print("[PASS] test_percentile_is_nearest_rank")


if __name__ == "__main__":
    test_oversized_request_is_not_dropped()
    test_driver_reports_unfinished_instead_of_hanging()
    test_percentile_is_nearest_rank()
