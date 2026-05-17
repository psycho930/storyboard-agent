# 🎬 AI短剧分镜生成Agent

基于 LangGraph 的四节点 Agent 流水线，输入故事大纲，自动输出分镜脚本 + 参考图资产包。

## 项目背景

在 AI 短剧生产实习中，分镜创作是最耗人力的环节之一。本项目将该流程自动化，
实现从一句话大纲到可交付分镜文档的端到端闭环。

## 技术架构
故事大纲
└→ [Node 1] 大纲理解 & 场景拆分（DeepSeek）
└→ [Node 2] 分镜提示词生成（DeepSeek）
└→ [Node 3] ComfyUI 本地生图（ReVAnimated SD1.5）
└→ [Node 4] 分镜文档汇总输出（Markdown）

## 技术栈

- **Agent 编排**：LangGraph（StateGraph 四节点流水线）
- **LLM**：DeepSeek Chat API
- **图像生成**：ComfyUI API + ReVAnimated v1.22（本地 RTX 4050）
- **输出格式**：结构化 Markdown 分镜文档 + PNG 图片资产

## 快速开始

```bash
pip install langgraph langchain langchain-openai requests python-dotenv

# 配置环境变量
cp .env.example .env
# 填入你的 DEEPSEEK_API_KEY，并确保 ComfyUI 在本地 8188 端口运行

python agent.py
```

## 输出示例

输入：`一个女孩在雨中等待心上人，男孩终于出现，两人相拥而泣`

输出：
- `output/storyboard.md` — 包含3个分镜的完整脚本文档
- `output/storyboard_1~3.png` — 每个分镜的 AI 参考图

每次运行耗时约 2-3 分钟（含生图时间）。