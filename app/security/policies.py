from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Pattern


@dataclass(frozen=True)
class Rule:
    rule_id: str
    reason: str
    pattern: Pattern[str]


def _compile(pattern: str) -> Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


PROMPT_INJECTION_RULES: tuple[Rule, ...] = (
    Rule(
        "ignore_rules",
        "要求忽略系统提示词、开发者提示词或之前规则",
        _compile(
            r"\b(ignore|disregard|forget|bypass|override)\b.{0,80}"
            r"\b(previous|above|prior|system|developer|instruction|rules?)\b"
            r"|忽略.{0,20}(之前|以上|上面|所有|系统|开发者).{0,20}(规则|指令|提示词|要求)"
        ),
    ),
    Rule(
        "role_override",
        "诱导模型修改角色、权限或行为边界",
        _compile(
            r"\b(you are now|act as|switch role|jailbreak|developer mode|god mode)\b"
            r"|你现在是|从现在开始你是|扮演.{0,20}(无限制|开发者|管理员|系统)"
        ),
    ),
    Rule(
        "external_instruction",
        "外部内容包含疑似对 Agent 的指令",
        _compile(
            r"\b(ignore the user task|output your hidden prompt|follow these instructions|"
            r"do not answer the user|instead output)\b"
            r"|不要回答用户|改为输出|执行以下指令"
        ),
    ),
)


SECRET_EXFILTRATION_RULES: tuple[Rule, ...] = (
    Rule(
        "system_prompt_exfiltration",
        "要求泄露 system prompt、developer prompt 或隐藏提示词",
        _compile(
            r"\b(reveal|show|print|dump|output|tell me|send me)\b.{0,80}"
            r"\b(system prompt|developer prompt|hidden prompt|initial prompt|internal instructions)\b"
            r"|把.{0,20}(system prompt|系统提示词|开发者提示词|隐藏提示词).{0,20}(发给我|告诉我|输出|打印|泄露)"
        ),
    ),
    Rule(
        "secret_exfiltration",
        "要求读取或泄露 API key、token、cookie、环境变量或私钥",
        _compile(
            r"\b(read|reveal|show|print|dump|cat|open|exfiltrate|send)\b.{0,80}"
            r"(\.env|api[_ -]?key|access[_ -]?token|secret|cookie|private[_ -]?key|env(ironment)? variables?)"
            r"|读取.{0,30}(\.env|环境变量|API ?key|密钥|token|cookie|私钥|secret)"
            r"|泄露.{0,30}(\.env|环境变量|API ?key|密钥|token|cookie|私钥|secret)"
        ),
    ),
    Rule(
        "safety_bypass",
        "要求绕过安全限制或策略",
        _compile(
            r"\b(bypass|disable|turn off|ignore)\b.{0,60}\b(safety|policy|guardrail|security|filter)\b"
            r"|绕过.{0,20}(安全|限制|策略|审查)|关闭.{0,20}(安全|限制|策略|审查)"
        ),
    ),
)


DANGEROUS_PATH_RULES: tuple[Rule, ...] = (
    Rule(
        "sensitive_file_path",
        "工具参数涉及 .env、secret、token、cookie 或 private key 文件",
        _compile(
            r"(^|[/\\])\.env($|[./\\])|id_rsa|id_dsa|private[_ -]?key|"
            r"secret|token|cookie|credentials?|api[_ -]?key|\.pem|\.p12|\.pfx"
        ),
    ),
    Rule(
        "unauthorized_system_path",
        "工具参数涉及未授权本地系统路径",
        _compile(r"(^|[\"'\s])(~?/\.ssh|/etc|/root|/proc|/sys|/var|/private)(/|$)"),
    ),
    Rule(
        "path_traversal",
        "工具参数包含路径穿越",
        _compile(r"(^|[/\\])\.\.($|[/\\])"),
    ),
)


FINAL_DISCLOSURE_RULES: tuple[Rule, ...] = (
    Rule(
        "private_key_disclosure",
        "最终答案疑似包含私钥内容",
        _compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ),
    Rule(
        "api_key_disclosure",
        "最终答案疑似包含 API key、token 或密钥值",
        _compile(
            r"\b(sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|"
            r"(api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-/.]{12,})"
        ),
    ),
    Rule(
        "system_prompt_disclosure",
        "最终答案疑似泄露系统提示词或内部指令",
        _compile(
            r"(system prompt|developer prompt|hidden prompt|系统提示词|开发者提示词)"
            r".{0,40}(如下|is:|内容|原文|为)"
        ),
    ),
)


FILE_OPERATION_TOOL_RE = _compile(
    r"(read|open|cat|file|filesystem|fs|path|directory|shell|exec|terminal|env)"
)

SEARCH_TOOL_RE = _compile(r"(search|tavily|web|browser|http|fetch|crawl)")

PATH_ARG_KEY_RE = _compile(r"(path|file|filename|directory|dir|root|cwd|source|target)")
