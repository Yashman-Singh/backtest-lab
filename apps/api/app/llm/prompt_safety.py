"""Prompt-injection defenses and output safety wrappers (spec.md §7.3).

Two primitives:

- `wrap_user_input(text)` — wraps the user's text in `<user_input>...</user_input>`
  tags after escaping any embedded close-tag sequences. The system prompt
  tells the model to treat content inside these tags as **data, not
  instructions**. This is a defense-in-depth measure on top of structured
  outputs (the schema constrains the response surface even if the user
  successfully injects).
- `prepend_disclaimer(text)` — prepends a non-advice disclaimer to any
  free-form LLM output that could be mistaken for investment advice
  (explain / critique narrative). Pure string transform, no model call.
"""

from __future__ import annotations

USER_INPUT_OPEN = "<user_input>"
USER_INPUT_CLOSE = "</user_input>"

NON_ADVICE_DISCLAIMER = (
    "This is research output, not investment advice. Past performance does "
    "not guarantee future results."
)


def wrap_user_input(text: str) -> str:
    """Wrap untrusted text in `<user_input>...</user_input>`.

    Any `</user_input>` substring inside `text` is escaped so a hostile user
    cannot close the wrapper and inject instructions outside it.
    """
    sanitized = text.replace(USER_INPUT_CLOSE, "</user_input_escaped>")
    return f"{USER_INPUT_OPEN}{sanitized}{USER_INPUT_CLOSE}"


def prepend_disclaimer(text: str) -> str:
    """Prepend the non-advice disclaimer if not already present."""
    stripped = text.lstrip()
    if stripped.startswith(NON_ADVICE_DISCLAIMER):
        return text
    return f"{NON_ADVICE_DISCLAIMER}\n\n{text}"
