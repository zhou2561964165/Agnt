import os
import re
import urllib.parse
import requests
from tavily import TavilyClient
from openai import OpenAI

# ==================== 系统提示词 ====================
AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thought和Action：

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束

请开始吧！
"""

DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-pro"
TAVILY_API_KEY = "你的 Tavily API Key"


# ==================== LLM 客户端 ====================
class OpenAICompatibleClient:
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        print("正在调用大语言模型...")
        try:
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False
            )
            answer = response.choices[0].message.content
            print("大语言模型响应成功。")
            return answer
        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return "错误:调用语言模型服务时出错。"


# ==================== 工具函数 ====================
def cn(s: str) -> str:
    weather_trans = {
        "mist": "薄雾",
        "sunny": "晴朗",
        "clear": "晴朗",
        "partly cloudy": "局部多云",
        "cloudy": "多云",
        "overcast": "阴天",
        "light rain": "小雨",
        "moderate rain": "中雨",
        "heavy rain": "大雨",
        "rain": "雨",
        "light snow": "小雪",
        "snow": "雪",
        "thunderstorm": "雷阵雨",
        "fog": "雾",
        "haze": "霾",
    }
    return weather_trans.get(s.lower().strip(), s)


def get_weather(city: str) -> str:
    """查询实时天气"""
    encoded_city = urllib.parse.quote(city)
    url = f"https://wttr.in/{encoded_city}?format=j1"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        current_condition = data["current_condition"][0]
        weather_desc = current_condition["weatherDesc"][0]["value"]
        temp_C = current_condition["temp_C"]
        return f"{city}当前天气：{cn(weather_desc)}，气温{temp_C}摄氏度"
    except requests.exceptions.RequestException as err:
        return f"错误：查询天气时遇到网络问题 - {err}"
    except (KeyError, IndexError) as e:
        return f"错误：解析天气数据失败，可能是城市名称无效 - {e}"


def get_attraction(city: str, weather: str) -> str:
    """根据天气推荐景点"""
    # 使用硬编码的 TAVILY_API_KEY
    tavily = TavilyClient(api_key=TAVILY_API_KEY)
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"

    try:
        r = tavily.search(query=query, search_depth="basic", include_answer=True)
        if r.get("answer"):
            return r["answer"]
        formatted_results = []
        for result in r.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}")
        if formatted_results:
            return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)
        return "抱歉，没有找到相关的旅游景点推荐"
    except Exception as e:
        return f"错误：执行Tavily搜索时出现问题 - {e}"


# ==================== 主控制流程 ====================
def main():
    available_tools = {
        "get_weather": get_weather,
        "get_attraction": get_attraction,
    }

    # 直接使用硬编码的 DeepSeek 配置
    llm = OpenAICompatibleClient(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )

    user_prompt = input()
    prompt_history = [f"用户请求: {user_prompt}"]
    print(f"用户输入: {user_prompt}\n" + "=" * 40)

    max_iterations = 10
    for i in range(max_iterations):
        print(f"--- 循环 {i + 1} ---\n")

        full_prompt = "\n".join(prompt_history)
        llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)

        # 截断多余 Action 对
        match = re.search(r'(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)', llm_output,
                          re.DOTALL)
        if match:
            truncated = match.group(1).strip()
            if truncated != llm_output.strip():
                llm_output = truncated
                print("已截断多余的 Thought-Action 对")

        print(f"模型输出:\n{llm_output}\n")
        prompt_history.append(llm_output)

        action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
        if not action_match:
            observation = "错误: 未能解析到 Action 字段。请确保严格遵循格式。"
            observation_str = f"Observation: {observation}"
            print(f"{observation_str}\n" + "=" * 40)
            prompt_history.append(observation_str)
            continue

        action_str = action_match.group(1).strip()

        if action_str.startswith("Finish"):
            final_answer_match = re.match(r"Finish\[(.*)\]", action_str)
            if final_answer_match:
                final_answer = final_answer_match.group(1)
                print(f"任务完成，最终答案: {final_answer}")
            else:
                print("任务完成，但无法提取最终答案。")
            break

        tool_match = re.search(r"(\w+)\(", action_str)
        args_match = re.search(r"\((.*)\)", action_str)
        if not tool_match or not args_match:
            observation = f"错误: Action 格式不正确。Action: {action_str}"
            observation_str = f"Observation: {observation}"
            print(f"{observation_str}\n" + "=" * 40)
            prompt_history.append(observation_str)
            continue

        tool_name = tool_match.group(1)
        args_str = args_match.group(1)

        # 解析参数（支持双引号和单引号）
        kwargs = {}
        pairs = re.findall(r'(\w+)="([^"]*)"', args_str)
        if not pairs:
            pairs = re.findall(r"(\w+)='([^']*)'", args_str)
        for key, value in pairs:
            kwargs[key] = value

        if tool_name in available_tools:
            try:
                observation = available_tools[tool_name](**kwargs)
            except Exception as e:
                observation = f"错误: 执行工具 '{tool_name}' 时发生异常 - {e}"
        else:
            observation = f"错误: 未定义的工具 '{tool_name}'"

        observation_str = f"Observation: {observation}"
        print(f"{observation_str}\n" + "=" * 40)
        prompt_history.append(observation_str)

    else:
        print("达到最大迭代次数，任务未完成。")


if __name__ == "__main__":
    main()