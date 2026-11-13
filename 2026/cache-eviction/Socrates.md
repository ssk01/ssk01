# 实验笔记

### Q: 如何用简化 C++ 比较 LRU、active/inactive、MGLRU 和 FG？
共享等大小 key 缓存与预生成请求，逐步引入复用保护、多代位置、频次驱动晋升。两种代模型使用同一固定回收保护阈值；FG 只增加访问路径晋升。按回收压力批次推进代，避免历史热点永久停留在年轻代。具体实现边界见 README；原始测量可用 `make bench` 在本地生成，结果解释保存在 RESULTS.md。

均匀独立请求下，满缓存的期望命中率为容量/随机域大小；Zipf 的非均匀概率让热点保护有用。长扫描与热点迁移分别检验抗污染与遗忘，固定 active 配额和压力 aging 存在不同取舍。
(2026-11-13 11:51)

实测：uniform 四策略约12.5%，Zipf 0.9 的 LRU/MGLRU-sim/FG 约58.69%/59.99%/62.43%，inactive/active 约62.73%。长扫描混合场景双队列更好；纯扫描全为0。CPU耗时与命中率分别报告，不把本地容器耗时推断为内核I/O性能。

### Q: 常见缓存benchmark还要测哪些模式，为什么算法排名会变化？
新增循环容量边界、八次短突发/同频次打乱、90%一次性/两次短命对象、快速/慢速双热点切换，共14种workload。burst排序从打乱约14%提高到89%，说明相同全局频次可有完全不同的时间局部性。双队列在一次性噪声下持久热点命中约99.97%，两次短命噪声会污染active，降至41.19%。快速热点切换FG68.10%高于LRU64.47%；慢切换FG84.14%低于LRU95.62%。独立驻留观测证实慢切换1024请求后FG仍保留768旧热点，新热点仅256，而LRU新热点577；FG的过渡更慢。代码、测试、结果与原始论文链接见README/RESULTS.md。
(2026-11-13)

### Q: MySQL InnoDB buffer pool 的 LRU 更像哪一种？
核对mysql/mysql-server的trunk源码（buf0lru.cc、buf0buf.cc、buf0buf.ic），并对照MySQL 8.4手册。最接近active/inactive的分段LRU：一条物理链表，以LRU_old分成young/new与old两段，默认old比例37%，新读入页在old段边界附近插入。old页首次访问记录access_time，后续访问只有距首次访问达到innodb_old_blocks_time（默认1000ms）才可晋升到全链表头部；窗口内的访问不重置首次时间。计时是晋升门槛，到时仍需访问触发，不是自动定时晋升。链表分段长度由buf_LRU_old_adjust_len维护，young尾部页可随边界调整进入old，最后在尾部扫描成为淘汰候选。
与demo相比：普通LRU每次命中移头；双队列第二次命中晋升；InnoDB加入首次访问后的时间过滤；MGLRU按多代与回收进度老化；FG额外使用频次驱动晋升。若短命页的重复访问都发生在首次访问后1秒内，InnoDB普通访问路径会保持其old身份，这针对表扫描过程中同页多次访问的假热点。示例：0ms首访、2/5/20ms再访保持old；1200ms再访且仍驻留、已发生淘汰且普通访问路径，则可晋升。
源码细节：buf_page_peek_if_too_old在freed_page_clock==0时跳过移动；old且非零阈值分支比较steady_clock now与access_time；young页由buf_page_peek_if_young根据freed_page_clock与约young区1/4大小判断是否值得刷新，减少每次hit改链表。buf0buf.cc某些Page_fetch::SCAN/PEEK_IF_IN_POOL路径跳过make_young，不能把所有SQL扫描自动等同于该模式。
工程复杂度还来自释放条件：buf_LRU_free_page跳过buffer-fixed与I/O-fixed页，不能完全释放脏页；flush list负责脏页写回、LRU负责候选次序，压缩页另有unzip_LRU可释放解压副本保留压缩页。该结论是源码分支检查，不是MySQL运行benchmark；本次未增加第五种策略或修改原有策略。
来源：
- https://dev.mysql.com/doc/refman/8.4/en/innodb-performance-midpoint_insertion.html
- https://dev.mysql.com/doc/refman/8.4/en/innodb-buffer-pool.html
- https://github.com/mysql/mysql-server/blob/trunk/storage/innobase/include/buf0buf.ic （buf_page_peek_if_too_old、buf_page_peek_if_young、buf_page_set_accessed）
- https://github.com/mysql/mysql-server/blob/trunk/storage/innobase/buf/buf0lru.cc （buf_LRU_add_block_low、buf_LRU_make_block_young、buf_LRU_old_adjust_len、buf_LRU_free_page）
- https://github.com/mysql/mysql-server/blob/trunk/storage/innobase/buf/buf0buf.cc （buf_page_make_young_if_needed、Page_fetch::SCAN）
(2026-11-13 12:08)

### Q: 为什么总命中率表看起来差不多，benchmark如何更有解释力？
总表混合对照组与鉴别组，也混合必然命中的短重复和考验淘汰选择的请求。新增固定trace容量扫描（256/512/1024/2048），所有策略与容量重放同一对象并核对指纹。固定256热点时双队列保护区从128增至256，热点命中52.24%→99.25%；two_hit下active误晋升导致优势反转。FG在大容量two_hit热点命中94.15% vs LRU79.83%，但全量miss仅减少约3.05%。慢切换C1024时FG miss15.86% vs LRU4.38%，约3.62倍，驻留证据支持旧保护释放慢。报告已将这类诊断、曲线与边界放在总表前；算法核心保持不变。
(2026-11-13)
