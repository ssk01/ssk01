# 从 LRU 到 MGLRU + FG：单线程 C++ 小实验

同一组 key 请求、同一缓存容量，逐步加入保护和遗忘机制。只缓存整数 key，所有条目等大；不做真实文件读写。核心代码在 [cache.h](cache.h)，从上到下阅读四个版本；[demo.cpp](demo.cpp) 提供状态回放、正确性检查与 benchmark。

```sh
make test
make trace                       # 逐次打印命中、淘汰、晋升、min/max_seq
make bench                       # 14 种 workload，结果写入 results/benchmark.csv
make diagnose                    # 热点切换后，新/旧工作集驻留数及窗口命中率
make sweep                       # 请求流不变，只扫描缓存容量
python3 plot_results.py           # 可选：重画容量曲线，需要 Matplotlib
./build/demo bench 256 400000 5   # 容量、测量请求数、seed 数
make sanitize                    # UBSan
make asan                        # 可选：ASan + UBSan，需要可工作的 ASan runtime
```

只需支持 C++17 的编译器和 make；二进制全部在 `build/`。汇总结果和解释见 [RESULTS.md](RESULTS.md)，逐步状态用 `make trace` 查看。仓库保留代码、汇总结果和曲线；原始 CSV 与运行日志在本地生成，不纳入版本控制。

## 1. LRU：最近访问的移到头部

`unordered_map` 找条目，双向链表记录顺序。每次命中移到 MRU，容量满了淘汰尾部。

```text
MRU [A B C D] LRU
访问 C → [C A B D]
访问新页 E → [E C A B]，淘汰 D
```

每次访问都是一次维护顺序的操作。一个超过容量的顺序扫描，会把之前的热点全部挤出去。

## 2. inactive / active：重复使用才获得保护

增加两条链表，新条目进入 inactive；再次命中晋升到 active。active 最多占一半容量，溢出时把其 LRU 降回 inactive；淘汰从 inactive 的 LRU 开始。

这样一次性扫表流量主要在 inactive 内竞争，能保留 active 热点。这里的 active 比例固定，属于 SLRU 风格教学模型，并非 Linux 经典 active/inactive LRU 的逐行移植。持续出现的新热点会挤走旧热点；纯粹的一次性扫描则可以长期保留 active 里的旧条目。这既是抗扫描能力，也可能让它保留已经不用的历史内容。

## 3. MGLRU-sim：把新旧位置分成四代

把两条队列改成四个代槽位：`G[min_seq] ... G[max_seq]`。代号单调增加，物理槽位取模 4；同代内按插入顺序扫描。

这个模型针对 buffered 文件缓存的思路：

- 新条目进入最老代，第一次访问令 `refs=1`。
- 命中只增加饱和频次 `refs`（最大 7），不调整链表。
- 回收扫描最老代；`refs>=3` 获得一次保护，晋升一代并把 refs 压到 2，其余条目淘汰。
- 老代空了推进 `min_seq`，至少保留两代；需要回收而只剩两代时，先创建新代。
- 另按回收压力批次推进代：每累计 `max(1, capacity/2)` 次淘汰，下一轮回收先 aging。这样持续流入最老代的一次性条目不会无限延缓老热点的老化。
- 四个槽都占用时，先把最老代剩余条目并入下一代，再复用空槽。此操作不释放条目、不补充 refs，也不算热度晋升。

```text
访问：         增加 refs
回收扫描：     refs >= 3 → 下一代，refs=2
               refs <= 2 → 淘汰
回收压力推进： max_seq++ → 没有重新晋升的页相对变老
```

真实 MGLRU 还用 refault 反馈决定哪些 tier 应受保护。为让这份 demo 容易读，我们固定 `tier_idx=1`：refs 0/1 属于 tier 0，2 属于 tier 1，3/4 属于 tier 2，5..7 属于 tier 3；只有后两档获得额外保护。

## 4. MGLRU-FG-sim：把一部分保护提前到访问时

与上一版共享入队、回收、aging 和固定阈值，只在命中路径加规则：

```text
refs++
如果已经在最新代：refs 饱和到 7
否则：
    refs > 7                    → 晋升一代，refs=3
    位于最老两代 且 refs >= 2    → 晋升一代，refs=min(refs,3)
    其余                        → 只更新 refs
```

四代为 G0..G3，A 初次 miss 入 G0 后连续访问，总计八次：

| A 的第几次访问（包含首次 miss） | 代 | refs |
|---|---:|---:|
| 1 | 0 | 1 |
| 2 | 1 | 2 |
| 3 | 2 | 3 |
| 4–7 | 2 | 4–7 |
| 8 | 3 | 3 |

整个序列 `max_seq=3`，由访问引起的晋升在现有代之间移动。后面持续 miss 产生回收压力，代窗口前进，A 停止访问就会重新进入老代竞争。`make trace` 会把这两段完整打印出来。

这里借用 FG v4 的普通文件访问频次规则；为便于单线程演示，直接移动链表，不实现逻辑晋升与物理移动分离。

## Benchmark 怎么比较

默认容量 C=1024、随机域 N=8C；每个 case 先预热 50,000 次，再测 400,000 次请求；seed=1..5。参数化预热长度是 `max(4C, measured_requests/8)`。每个 workload/seed 预生成一次 trace，四策略重放完全相同的输入。计时排除生成 trace、预热、构造和析构，包含查找、策略维护、条目分配释放和统计；策略运行顺序随 seed 轮换。

| workload | 访问分布 | 想观察什么 |
|---|---|---|
| uniform | 独立均匀随机，N=8C | 满缓存命中率理论值 C/N=12.5% |
| zipf_0.9 | `P(key=k) ∝ (k+1)^(-0.9)` | 随机次序、非均匀热度 |
| zipf_1.2 | 同上，指数 1.2 | 热度更集中 |
| scan | 循环顺序扫描 8C 个不同 key | 复用距离超过容量、没有固定热点 |
| hot_scan | 12C 次访问 C/4 大小的热点，再扫 8C 个不相交 key，循环 | 长扫描对热点的污染 |
| hot_shift | 90% 访问 C/4 大小的热点，10% 均匀噪声；每 8C 请求切换热点，共四组循环 | 旧热度消退、新热点接替 |
| loop_fit / loop_over | 周期性访问 C / C+1 个 key | 工作集跨越容量边界时的命中率断崖 |
| burst8 / burst8_shuffled | 均匀抽取 key 后连续访问八次；后一组打乱同一完整请求流 | 保持全局访问次数，改变时间局部性 |
| one_hit / two_hit | 每20次请求先2次访问 C/4 持久热点，再18次冷访问；冷key只出现一次 / 连续两次 | 过滤一次性对象，以及短促重复对保护的误导 |
| phase_fast / phase_slow | 两组互不相交的 3C/4 大小热点，每 C/2 / 16C 请求切换 | 同样的工作集，变化速度如何影响保留与遗忘 |


新增 workload 是依据常见模式设计的可控合成实验，参数并非直接照搬论文。`burst8_shuffled` 保留包含预热在内的整个请求流的精确频次直方图；由于有限样本和无放回排列，它与 `uniform` 的独立均匀抽样不同。

这些模式对应的原始资料：

- [LIRS, SIGMETRICS 2002](https://ranger.uta.edu/~sjiang/pubs/papers/jiang02_LIRS.pdf)：扫描污染、略大于缓存的循环访问、复用距离。
- [ARC, FAST 2003](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache)：最近使用与重复使用之间的适应，以及抗扫描。
- [S3-FIFO 作者说明](https://cachemon.github.io/S3-FIFO-website/blog/2023/08/01/fifo-queues-are-all-you-need-for-cache-eviction/)：真实 traces 中的 one-hit wonders 与快速淘汰。
- [CacheBench 配置](https://cachelib.org/docs/Cache_Library_User_Guides/Configuring_cachebench_parameters/)：真实 trace 回放、多 pool、key 热度与对象大小分布。对象大小和回源代价属于另一组实验维度，本 demo 统一等大小 key。

`make sweep` 将请求流生成规模固定为1024，再分别使用256/512/1024/2048容量；输出 `results/capacity-sweep.csv`。它与 `bench` 中同时按容量缩放工作负载的模式区分开，适合找容量边界。`trace_fingerprint`核对同一workload/seed是否重放同一完整请求流。

CSV 的 `hit_pct` 是总命中率；`hot_hits/hot_requests` 单独反映两个混合 workload 的热点请求命中率。`ns_per_op` 是这份单线程容器实现的 CPU 耗时；不同策略元数据量也不同，不作为内核 IOPS 预测。`ages/promotions/scanned` 用于解释代模型行为，LRU 和双队列没有对应的代扫描。

## 与内核的边界及来源

这是机制实验，不是内核的性能复现。代模型有意省略匿名页与 swap、PTE accessed bit 扫描、memcg/NUMA、多页 folio、dirty/writeback、refault shadow/PID 和并发。所有 key 都当作可直接丢弃的干净未映射缓存页。

为了隔离访问时晋升的作用，两个代模型统一使用最老代入队、refs 1..7、固定 tier 阈值、保护后 refs=2；这些统一规则不能用于声称逐项复现主线 MGLRU 与 FG 的完整差异。固定淘汰批次 aging 是本 demo 的调度简化，真实内核由回收优先级、代窗口等状态决定。测试证实这里的旧热度能消退；Linux 的决策还依赖被省略的反馈。

- [Linux MGLRU 文档](https://docs.kernel.org/mm/multigen_lru.html)
- [mm/vmscan.c](https://github.com/torvalds/linux/blob/master/mm/vmscan.c)：`should_run_aging`、`inc_max_seq`、`sort_folio`、`evict_folios`
- [MGLRU-FG v4 patch 04](https://lore.landau.one/lkml/20261016-mglru-fg-v4-4-2106750c0bfa@tencent.com/)：访问时晋升、频次阈值与保护后削减

阅读顺序：先看 `LRU::access`，再看 `ActiveInactive::access`，然后看 `MultiGen::evict/age`，最后看 `MultiGen::access` 中的 `fg` 分支；配合 trace 能直接看见每次状态变化。
