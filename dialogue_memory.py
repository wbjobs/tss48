import json
import os
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.chat_models import ChatOllama

from config import Config


class DialogueMemory:
    def __init__(self, session_id: Optional[str] = None):
        Config.ensure_dirs()
        self.session_id = session_id or str(uuid.uuid4())
        self.history: List[Dict] = []
        self.summary: str = ""
        self.summary_count: int = 0
        self._llm = ChatOllama(
            base_url=Config.OLLAMA_BASE_URL,
            model=Config.LLM_MODEL,
            temperature=0.3,
            num_predict=512,
        )
        self._load()

    def _get_save_path(self) -> str:
        return os.path.join(Config.CHAT_HISTORY_DIR, f"{self.session_id}.json")

    def _save(self) -> None:
        data = {
            "session_id": self.session_id,
            "history": self.history,
            "summary": self.summary,
            "summary_count": self.summary_count,
            "updated_at": datetime.now().isoformat(),
        }
        try:
            with open(self._get_save_path(), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _load(self) -> None:
        path = self._get_save_path()
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.history = data.get("history", [])
                    self.summary = data.get("summary", "")
                    self.summary_count = data.get("summary_count", 0)
            except Exception:
                pass

    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        if role not in ["user", "assistant"]:
            raise ValueError(f"Invalid role: {role}")

        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
        }
        self.history.append(message)

        if len(self.history) > Config.MAX_DIALOGUE_HISTORY * 2:
            self.history = self.history[-Config.MAX_DIALOGUE_HISTORY * 2:]

        total_messages = len(self.history) // 2
        if total_messages > 0 and total_messages % Config.DIALOGUE_SUMMARY_INTERVAL == 0:
            self._generate_summary()

        self._save()

    def _generate_summary(self) -> None:
        recent_history = self.history[-Config.DIALOGUE_SUMMARY_INTERVAL * 2:]
        context = self._format_history_for_summary(recent_history)

        system_prompt = """你是一个对话摘要助手。请用简洁的中文总结这段对话的核心内容，特别关注：
1. 用户提到的实体、人名、地名、事件
2. 已经获取的信息和结论
3. 尚未解决的问题
4. 用户的关注点和兴趣点

输出格式：
- 实体列表：[逗号分隔的关键实体]
- 对话摘要：[不超过200字的核心内容总结]
- 待解决问题：[如果有的话]"""

        user_prompt = f"已有摘要：{self.summary if self.summary else '无'}\n\n新增对话：\n{context}\n\n请更新摘要："

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = self._llm.invoke(messages)
            self.summary = response.content.strip()
            self.summary_count += 1
        except Exception:
            pass

    def _format_history_for_summary(self, history: List[Dict]) -> str:
        parts = []
        for msg in history:
            role = "用户" if msg["role"] == "user" else "助手"
            parts.append(f"{role}: {msg['content']}")
        return "\n".join(parts)

    def get_context_window(self, window_size: int = 5) -> str:
        recent = self.history[-window_size * 2:]
        parts = []
        for msg in recent:
            role = "用户" if msg["role"] == "user" else "助手"
            parts.append(f"{role}: {msg['content']}")
        return "\n".join(parts)

    def get_full_context(self) -> str:
        parts = []
        if self.summary:
            parts.append(f"【对话摘要】\n{self.summary}")
        recent = self.history[-10:]
        if recent:
            parts.append("\n【最近对话】")
            for msg in recent:
                role = "用户" if msg["role"] == "user" else "助手"
                parts.append(f"{role}: {msg['content']}")
        return "\n".join(parts)

    def resolve_reference(self, current_query: str) -> str:
        if not self.history:
            return current_query

        pronouns = ["它", "他", "她", "它们", "他们", "她们", "这个", "那个", "这些", "那些", "那个", "这个"]
        has_pronoun = any(p in current_query for p in pronouns)

        if not has_pronoun and len(current_query) > 15:
            return current_query

        context = self.get_context_window(3)
        system_prompt = """你是一个指代消解助手。请根据对话历史，将用户当前问题中的指代词（如"它"、"那个"、"这个"等）替换为具体的实体名称。
如果问题中没有需要消解的指代，直接返回原问题。
只返回消解后的问题文本，不要输出其他内容。"""

        user_prompt = f"对话历史：\n{context}\n\n当前问题：{current_query}\n\n消解后的问题："

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = self._llm.invoke(messages)
            resolved = response.content.strip()
            if resolved and len(resolved) > 0:
                return resolved
        except Exception:
            pass

        return current_query

    def get_retrieval_query(self, current_query: str) -> str:
        resolved_query = self.resolve_reference(current_query)
        context = self.get_context_window(2)

        if not context:
            return resolved_query

        system_prompt = """你是一个检索查询优化助手。请结合对话历史，将用户当前问题改写为一个适合知识库检索的查询语句。
要求：
1. 补全省略的上下文信息
2. 消解所有指代
3. 提取核心关键词
4. 用简洁的中文输出，不超过50字
5. 只输出改写后的查询，不要其他内容"""

        user_prompt = f"对话历史：\n{context}\n\n当前问题：{current_query}\n\n检索查询："

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = self._llm.invoke(messages)
            retrieval_query = response.content.strip()
            if retrieval_query:
                return retrieval_query
        except Exception:
            pass

        return resolved_query

    def clear(self) -> None:
        self.history = []
        self.summary = ""
        self.summary_count = 0
        path = self._get_save_path()
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass

    def get_stats(self) -> Dict:
        return {
            "session_id": self.session_id,
            "total_messages": len(self.history),
            "user_messages": sum(1 for m in self.history if m["role"] == "user"),
            "assistant_messages": sum(1 for m in self.history if m["role"] == "assistant"),
            "summary_count": self.summary_count,
            "has_summary": bool(self.summary),
        }
