"""
loi — Long Output Inference：长输出（2048 in / 8192 out）推理优化工具集。

按层组织（层号即 README 里的阅读顺序）：

    loi.scheduler        01 长输出感知调度 v1→v4 + 虚拟时钟 / 模拟驱动 / 负载生成
    loi.prefill_decode   02 chunked prefill 调优、prefill/decode 占比与解耦
    loi.kernel           03 长上下文 attention kernel 选择与退化检测
    loi.taskflow         04 大纲-续写、断点续写、长度预测、质量监控
    loi.kv               05 三级 KV cache、分页回收、预算水位线、KV 占用公式
    loi.integration      06 端到端 pipeline 与 vLLM / SGLang / TRT-LLM 对接骨架
    loi.reporting        实验输出排版（按东亚字符宽度对齐的表格）

设计约束：除 `loi.prefill_decode.experiments.profile_real_gpu` 等少数需要
GPU / transformers 的可选脚本外，全部模块**只用标准库**即可运行，
因此 39 个回归用例可以在任何 CI 上几秒跑完。

典型用法：

    from loi.scheduler import Request, DynamicBatchScheduler, run
    from loi.kv.kv_math import kv_gb

    print(kv_gb(8192, num_layers=32, num_kv_heads=8, head_dim=128))   # 1.0 GiB

命令行入口：

    python -m loi.scheduler.benchmarks.benchmark_tail_latency
    python -m loi.kv.experiments.kv_capacity_scan
    python scripts/run_all_experiments.py
"""

__version__ = "0.2.0"
