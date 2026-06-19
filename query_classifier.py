import re
from typing import Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.chat_models import ChatOllama

from config import Config


class QueryClassifier:
    def __init__(self):
        self.llm = ChatOllama(
            base_url=Config.OLLAMA_BASE_URL,
            model=Config.QUERY_CLASSIFIER_MODEL,
            temperature=Config.CLASSIFIER_TEMPERATURE,
            num_predict=100,
        )

        self._calculation_keywords = [
            "计算", "算一下", "求", "等于", "多少", "总和", "平均", "均值",
            "统计", "合计", "百分比", "比例", "差值", "最大", "最小",
            "排序", "排名", "分析", "画", "图表", "plot", "chart",
            "calculate", "compute", "sum", "average", "total", "max", "min",
            "percent", "ratio", "mean", "median",
        ]

        self._chat_keywords = [
            "你好", "您好", "hi", "hello", "嗨", "哈喽",
            "谢谢", "感谢", "thanks", "thank you",
            "再见", "拜拜", "bye", "goodbye",
            "你是谁", "介绍", "名字", "你叫什么",
            "天气", "时间", "日期", "今天",
            "无聊", "聊天", "聊聊", "陪我",
            "开玩笑", "笑话", "有趣",
        ]

        self._fact_keywords = [
            "什么", "哪里", "何时", "怎么", "如何", "为什么", "哪些",
            "介绍", "解释", "说明", "描述", "举例",
            "文档", "报告", "表格", "数据", "内容",
            "根据", "依据", "参考", "显示", "表明",
            "what", "where", "when", "how", "why", "which",
            "explain", "describe", "tell", "about",
        ]

    def _keyword_score(self, query: str) -> Dict[str, float]:
        query_lower = query.lower()
        scores = {"fact": 0.0, "calculation": 0.0, "chat": 0.0}

        for kw in self._calculation_keywords:
            if kw.lower() in query_lower:
                scores["calculation"] += 1.5

        for kw in self._chat_keywords:
            if kw.lower() in query_lower:
                scores["chat"] += 1.5

        for kw in self._fact_keywords:
            if kw.lower() in query_lower:
                scores["fact"] += 1.0

        if re.search(r"[\d+\-*/=％]|(\d+\.\d+)|(\d+%)", query):
            scores["calculation"] += 1.0

        if any(op in query for op in ["+", "-", "*", "/", "=", "×", "÷"]):
            scores["calculation"] += 2.0

        if "文档" in query or "资料" in query or "文件" in query:
            scores["fact"] += 2.0

        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}

        return scores

    def _llm_classify(self, query: str, dialogue_context: str = "") -> Tuple[str, float, Dict[str, float]]:
        system_prompt = """你是一个问题分类器。请将用户的问题分类为以下三种类型之一：

1. fact - 事实查询：用户询问文档中的具体事实、数据、内容等，需要检索知识库
2. calculation - 计算推理：用户需要进行数学计算、数据分析、统计、图表生成等，需要编写和执行代码
3. chat - 闲聊对话：用户的问候、日常聊天、情感交流等，不需要检索文档或计算

只返回 JSON 格式，不要输出其他内容：
{"type": "fact/calculation/chat", "confidence": 0.0-1.0, "reason": "简短分类理由"}"""

        context_info = f"\n\n对话历史上下文:\n{dialogue_context}" if dialogue_context else ""
        user_prompt = f"用户问题：{query}{context_info}\n\n请分类："

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = self.llm.invoke(messages)
            content = response.content.strip()

            import json
            try:
                start = content.find("{")
                end = content.rfind("}") + 1
                if start >= 0 and end > start:
                    json_str = content[start:end]
                    result = json.loads(json_str)
                    q_type = result.get("type", "fact")
                    confidence = float(result.get("confidence", 0.5))
                    if q_type not in ["fact", "calculation", "chat"]:
                        q_type = "fact"
                    return q_type, confidence, {}
            except Exception:
                pass

            if "calculation" in content or "计算" in content:
                return "calculation", 0.6, {}
            elif "chat" in content or "闲聊" in content:
                return "chat", 0.6, {}
            else:
                return "fact", 0.6, {}

        except Exception:
            return "fact", 0.5, {}

    def classify(
        self,
        query: str,
        dialogue_context: str = "",
        has_documents: bool = True,
    ) -> Tuple[str, float, Dict[str, float]]:
        kw_scores = self._keyword_score(query)
        max_kw = max(kw_scores.values()) if kw_scores else 0

        if max_kw > 0.6:
            kw_type = max(kw_scores, key=kw_scores.get)
            if kw_scores[kw_type] > 0.7:
                return kw_type, kw_scores[kw_type], kw_scores

        llm_type, llm_confidence, _ = self._llm_classify(query, dialogue_context)

        if llm_type in kw_scores and kw_scores[llm_type] > 0:
            final_confidence = 0.5 * llm_confidence + 0.5 * kw_scores[llm_type]
        else:
            final_confidence = llm_confidence

        if not has_documents and llm_type == "fact":
            if kw_scores.get("chat", 0) > kw_scores.get("calculation", 0):
                return "chat", max(0.5, final_confidence), kw_scores
            elif kw_scores.get("calculation", 0) > 0.3:
                return "calculation", max(0.5, final_confidence), kw_scores

        return llm_type, final_confidence, kw_scores
