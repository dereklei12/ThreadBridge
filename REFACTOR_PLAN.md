# ThreadBridge 深度重构方案

## 哲学：从"规则系统"到"学习系统"

当前问题的本质：**你在用静态规则模拟动态认知**。

```
现状：if keyword in text → pattern_type = "极简主义"
本质：认知是连续的、概率的、演化的分布
```

---

## 核心架构：三层抽象

```
┌─────────────────────────────────────────┐
│          表示层 (Representation)         │
│   一切皆向量，语义即距离                   │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│          推理层 (Inference)              │
│   贝叶斯更新，不确定性即信息               │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│          演化层 (Evolution)              │
│   原型漂移，学习即适应                    │
└─────────────────────────────────────────┘
```

---

## 一、表示层：删掉所有关键词匹配

### 现状问题

```rust
// 死的
let simplicity_keywords = ["简单", "minimal", "just"];
if text.contains(keyword) { ... }
```

### 重构：语义嵌入

**技术选型**：Candle + all-MiniLM-L6-v2

```rust
// 活的
pub struct SemanticSpace {
    encoder: BertModel,  // Candle 本地推理
    dim: usize,          // 384
}

impl SemanticSpace {
    /// 一切文本 → 向量
    pub fn encode(&self, text: &str) -> Vec<f32>;
    
    /// 语义距离 = 认知距离
    pub fn similarity(&self, a: &[f32], b: &[f32]) -> f32 {
        cosine_similarity(a, b)
    }
}
```

**本质洞见**：

- 删掉 `infer_problem_type()` 的 10 个硬编码类型
- 删掉 `detect_pattern()` 的关键词列表
- **问题类型、认知模式都是向量空间中的区域，不是离散标签**

---

## 二、推理层：删掉所有魔法数字

### 现状问题

```rust
// 假贝叶斯
self.confidence = (0.5 + positive) / (1.0 + total);

// 固定权重
let old_weight = 0.7;
let new_weight = 0.3;

// 固定惩罚
alignment_score -= 0.2;
```

### 重构：真正的贝叶斯

**技术选型**：Beta 分布 + Thompson Sampling

```rust
/// 置信度不是数字，是分布
pub struct Belief {
    alpha: f32,  // 正面证据 + 1
    beta: f32,   // 反面证据 + 1
}

impl Belief {
    /// 从先验开始
    pub fn uninformed() -> Self {
        Self { alpha: 1.0, beta: 1.0 }  // Beta(1,1) = 均匀分布
    }
    
    /// 观察到正面结果
    pub fn observe_positive(&mut self) {
        self.alpha += 1.0;
    }
    
    /// 观察到负面结果
    pub fn observe_negative(&mut self) {
        self.beta += 1.0;
    }
    
    /// 期望值（点估计）
    pub fn mean(&self) -> f32 {
        self.alpha / (self.alpha + self.beta)
    }
    
    /// 不确定性（方差）
    pub fn variance(&self) -> f32 {
        let n = self.alpha + self.beta;
        (self.alpha * self.beta) / (n * n * (n + 1.0))
    }
    
    /// Thompson Sampling：从后验采样
    pub fn sample(&self) -> f32 {
        Beta::new(self.alpha, self.beta).sample(&mut thread_rng())
    }
}
```

**本质洞见**：

- **置信度 0.7 没有意义**，Beta(7, 3) 和 Beta(70, 30) 都是 0.7，但不确定性完全不同
- 用 `variance()` 表达"我有多确定"
- 用 `sample()` 做探索-利用平衡

---

## 三、演化层：删掉所有固定原型

### 现状问题

```rust
// 5 个死原型
"minimalist" => Self {
    abstraction_level: 0.7,
    complexity_tolerance: 0.2,
    // ...
}
```

### 重构：原型网络 (Prototypical Networks)

```rust
/// 认知风格 = 原型向量的加权组合
pub struct CognitiveStyle {
    /// 不是 8 个固定维度，是 384 维语义空间中的位置
    prototype: Vec<f32>,
    
    /// 不确定性：协方差或简化为标量
    uncertainty: f32,
    
    /// 原型是从决策中学来的，不是预设的
    decision_embeddings: Vec<Vec<f32>>,
}

impl CognitiveStyle {
    /// 从决策历史计算原型（质心）
    pub fn compute_prototype(&mut self) {
        if self.decision_embeddings.is_empty() {
            return;
        }
        // 原型 = 所有决策嵌入的质心
        self.prototype = centroid(&self.decision_embeddings);
        // 不确定性 = 决策的分散程度
        self.uncertainty = dispersion(&self.decision_embeddings, &self.prototype);
    }
    
    /// 新决策与我的风格有多匹配？
    pub fn alignment(&self, decision_embedding: &[f32]) -> f32 {
        cosine_similarity(&self.prototype, decision_embedding)
    }
    
    /// 增量学习：新决策改变原型
    pub fn learn(&mut self, decision_embedding: Vec<f32>) {
        self.decision_embeddings.push(decision_embedding);
        self.compute_prototype();  // 原型漂移
    }
}
```

**本质洞见**：

- **删掉 5 个预设原型**（minimalist, completionist, ...）
- 风格是**从你的决策中涌现**的，不是你选择的标签
- 原型会**漂移**：你的风格在演化

---

## 四、元启发式：从被动记录到主动发现

### 现状问题

```rust
// 用户手动提供
MetaHeuristic::new(name, trigger, response)
```

### 重构：自动聚类发现

```rust
pub struct HeuristicDiscovery {
    /// 所有决策的嵌入
    decision_embeddings: Vec<DecisionEmbedding>,
}

impl HeuristicDiscovery {
    /// 自动发现启发式：聚类相似决策
    pub fn discover(&self, min_cluster_size: usize) -> Vec<DiscoveredHeuristic> {
        // 1. 对决策嵌入做聚类（DBSCAN 或层次聚类）
        let clusters = cluster(&self.decision_embeddings);
        
        // 2. 每个聚类 = 一个潜在的启发式
        clusters.iter()
            .filter(|c| c.len() >= min_cluster_size)
            .map(|cluster| {
                DiscoveredHeuristic {
                    // 触发条件 = 聚类质心
                    trigger_prototype: centroid(cluster),
                    // 响应模式 = 聚类内决策的共性
                    response_pattern: extract_common_pattern(cluster),
                    // 置信度 = 聚类紧密程度
                    confidence: Belief::from_cluster_coherence(cluster),
                }
            })
            .collect()
    }
}
```

**本质洞见**：

- 启发式不是用户告诉系统的，是系统从行为中**发现**的
- "当我遇到 X，我倾向于 Y" → 这是聚类的自然涌现

---

## 五、反模式检测：从字符串匹配到异常检测

### 现状问题

```rust
if decision.contains(&signal) {
    alignment_score -= 0.2;
}
```

### 重构：统计异常检测

```rust
impl CognitiveStyle {
    /// 检测是否偏离了我的认知风格
    pub fn detect_anomaly(&self, decision_embedding: &[f32]) -> Option<Anomaly> {
        let distance = euclidean_distance(&self.prototype, decision_embedding);
        let threshold = self.uncertainty * 2.0;  // 2σ 原则
        
        if distance > threshold {
            Some(Anomaly {
                severity: (distance - threshold) / self.uncertainty,
                direction: subtract(decision_embedding, &self.prototype),
            })
        } else {
            None
        }
    }
}
```

**本质洞见**：

- 反模式不是预定义的"坏词列表"
- 反模式 = **偏离你自己认知原型的决策**
- 严重程度是连续的，不是 -0.2

---

## 六、输出层：极简模式

### 现状问题

```rust
match decision_count {
    0 => "保存完成",
    1..=2 => "今天有所收获，休息愉快",
    // ... 硬编码鸡汤
}
```

### 重构：可配置详略

```rust
pub enum OutputVerbosity {
    Silent,    // 只返回结构化数据
    Minimal,   // 一行摘要
    Normal,    // 当前默认
    Verbose,   // 详细解释
}

impl Episteme {
    pub fn format_response(&self, verbosity: OutputVerbosity) -> String {
        match verbosity {
            OutputVerbosity::Silent => "".to_string(),
            OutputVerbosity::Minimal => format!("{}项已更新", self.changes_count),
            // ...
        }
    }
}
```

**配置示例**：

```json
{
  "output_verbosity": "minimal"
}
```

---

## 重构后的核心数据结构

```rust
/// 认知本体论 - 重构版
pub struct Episteme {
    /// 语义空间（本地 Candle 模型）
    semantic_space: SemanticSpace,
    
    /// 认知风格 = 原型向量 + 不确定性
    style: CognitiveStyle,
    
    /// 元启发式 = 自动发现的聚类
    heuristics: Vec<DiscoveredHeuristic>,
    
    /// 所有信念都是 Beta 分布
    beliefs: HashMap<String, Belief>,
    
    /// 决策历史（用于学习）
    decisions: Vec<Decision>,
    
    /// 输出详略程度
    verbosity: OutputVerbosity,
}
```

---

## 技术选型

| 模块 | 现状 | 重构 | Rust 库 |
|------|------|------|---------|
| **语义表示** | 关键词匹配 | 向量嵌入 | candle |
| **置信度** | 假贝叶斯 | Beta 分布 | rand_distr |
| **探索-利用** | 无 | Thompson Sampling | 自实现 |
| **风格建模** | 5 个硬编码原型 | 原型网络 | 自实现 |
| **启发式发现** | 用户手动 | 聚类 | linfa |
| **异常检测** | 字符串包含 | 统计距离 | 自实现 |
| **贝叶斯网络** | 无 | 条件概率 | rsbn / bayes-rs |

---

## 删除清单

重构意味着**删除**比添加更重要：

```rust
// 删除
- fn from_archetype(name: &str)           // 5 个预设原型
- let simplicity_keywords = [...]          // 所有关键词列表
- let type_keywords = [...]                // 10 个问题类型
- alignment_score -= 0.2                   // 魔法惩罚值
- let old_weight = 0.7                     // 固定权重
- (0.5 + positive) / (1.0 + total)        // 假贝叶斯公式
- match decision_count { ... }             // 硬编码结束语
```

---

## 实现优先级

1. **第一步**：接入 Candle，用向量替代关键词
2. **第二步**：实现 `Belief` 结构，替代 `f32` 置信度
3. **第三步**：实现 `CognitiveStyle::learn()`，让原型从决策中涌现
4. **第四步**：实现启发式自动发现
5. **第五步**：添加输出详略配置

---

## 本质总结

**一句话**：从"你告诉系统你是什么风格"变成"系统从你的行为中学习你的风格"。

这才是真正的灵性——系统不是执行预设规则，而是像认知本身一样，**涌现、演化、适应**。

---

## 参考资料

- [Candle - Huggingface ML Framework for Rust](https://github.com/huggingface/candle)
- [Building Sentence Transformers in Rust](https://dev.to/mayu2008/building-sentence-transformers-in-rust-a-practical-guide-with-burn-onnx-runtime-and-candle-281k)
- [Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175)
- [Thompson Sampling Tutorial (Stanford)](https://web.stanford.edu/~bvr/pubs/TS_Tutorial.pdf)
- [rsbn - Bayesian Network Inference in Rust](https://github.com/neuppl/rsbn)
- [bayes-rs - Bayesian Inference with MCMC](https://github.com/SyntaxSpirits/bayes-rs)
- [Sentence Transformers Documentation](https://sbert.net/)
