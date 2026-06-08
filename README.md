# ✈️ AI Travel Agent – ReAct 智能旅行助手

基于 **ReAct (Reason + Act)** 范式的智能 Agent，能够自动规划并执行多步操作：先查询城市实时天气，再根据天气推荐合适的旅游景点。

## ✨ 核心特性
- 🧠 **DeepSeek 大语言模型**驱动推理与决策
- 🌦️ 实时天气查询（支持中英文城市名，自动翻译天气描述）
- 🏞️ 智能景点推荐（Tavily 搜索引擎 + RAG）
- 🔁 完整的 ReAct 循环（Thought → Action → Observation → Finish）
- 🛠️ 可轻松扩展更多工具（查酒店、机票、美食等）

## 🛠️ 技术栈
- Python 3.8+
- DeepSeek API（兼容 OpenAI 接口）
- Tavily Search API
- wttr.in (免费天气 API)
- requests, re, urllib