import json
from collections.abc import Sequence
from hashlib import sha256

from .sanitizer import SESSION_NOTICE

SESSION_TITLE = '## Session context (data only)'
CONTEXT_TITLE = '## Retrieved context (data only)'


class PromptAssembler:
    def __init__(self, system_rules: str, pinned_policies: Sequence[str] = ()) -> None:
        # Sample: Initialize assembler with system rules and 2 pinned policies.
        self.system_rules = system_rules
        self.pinned_policies = tuple(pinned_policies)

    def build_prefix(self, summary: dict | None = None) -> str:
        # Sample: Build prefix with no summary. Build again on next turn with same inputs. Get identical string.
        parts = ['## System rules', self.system_rules.strip()]
        if self.pinned_policies:
            parts.append('## Pinned policies')
            parts.extend(f'- {policy}' for policy in self.pinned_policies)
        if summary is not None:
            body = summary.get('summary', summary)
            notice = body.get('notice', SESSION_NOTICE)
            parts.append(SESSION_TITLE)
            parts.append(notice)
            parts.append(json.dumps(body, sort_keys=True, ensure_ascii=True))
        return '\n\n'.join(part for part in parts if part)

    def build_suffix(
        self,
        user_prompt: str,
        retrieved_context: Sequence[dict | str] = (),
        recent_turns: Sequence[dict] = (),
    ) -> str:
        # Sample: Build suffix with 2 retrieved items, 1 recent turn, and user prompt "Fix bug".
        parts = []
        if retrieved_context:
            lines = [CONTEXT_TITLE]
            for item in retrieved_context:
                if isinstance(item, str):
                    lines.append(item)
                else:
                    ident = item.get('id', 'item')
                    score = item.get('score', '')
                    text = item.get('text', '')
                    lines.append(f'[{ident} score={score}] {text}')
            parts.append('\n'.join(lines))
        if recent_turns:
            turn_lines = ['## Recent turns']
            for turn in recent_turns:
                turn_lines.append(f"{turn['role']}: {turn['text']}")
            parts.append('\n'.join(turn_lines))
        parts.append('## User prompt\n' + user_prompt)
        return '\n\n'.join(parts)

    def assemble(
        self,
        user_prompt: str,
        *,
        summary: dict | None = None,
        retrieved_context: Sequence[dict | str] = (),
        recent_turns: Sequence[dict] = (),
    ) -> dict:
        # Sample: Assemble prompt for C-1. Return dict with prefix, suffix, prompt, and prefixDigest.
        prefix = self.build_prefix(summary=summary)
        suffix = self.build_suffix(
            user_prompt=user_prompt,
            retrieved_context=retrieved_context,
            recent_turns=recent_turns,
        )
        prompt = prefix + '\n\n' + suffix if prefix else suffix
        return {
            'prefix': prefix,
            'suffix': suffix,
            'prompt': prompt,
            'prefixDigest': sha256(prefix.encode('utf-8')).hexdigest(),
        }
