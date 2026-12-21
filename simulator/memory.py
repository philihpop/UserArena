"""Zero-shot episodic (EM) and preference (PM) memory for UserArena rollouts.

Working memory (WM) is UserArena's existing interaction history, so it is not
here yet: rollout.py only sets its size to x steps.

EM and PM are plain text written by the simulator itself, as two extra fields
in the same JSON response as its action. This module only
  1. tells the model about them (prompt text),
  2. cuts them to their token limits (y for EM, z for PM),
  3. stores them between steps and shows them in the next prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from .prompts import OUTPUT_FORMAT_BLOCK, count_tokens


# ---------------------------------------------------------------------------
# Part 1. Prompt text: memory rules and the new response format
# ---------------------------------------------------------------------------

# MEMORY_RULES_BLOCK = """# Memory rules
# Your context has three kinds of memory{scope}.
# - Working memory: the interaction history, which keeps your {x} most recent steps with their page states, rationales and actions; the latest {x_img} of them also include their screenshots.
# - Episodic memory records facts about what happened: items you opened, compared, added to cart or bought, items you rejected and why, and other important decisions. It does not record preferences. Keep it within {y} tokens: rewrite it as a whole, keep the facts most useful for later decisions, and drop stale details.
# - Preference memory records stable, reusable preferences: liked and disliked attributes, comparison criteria, price range and purchase intent. Update it only when there is clear evidence, such as add-to-cart, buy, or in-depth browsing of a product page. Keep it within {z} tokens.
# After choosing the action, return each of episodic and preference memory in full as it should be after this step, or null to keep it unchanged. Do not update a memory on weak evidence. Text beyond the limit is cut, oldest lines first."""

# MEMORY_OUTPUT_FORMAT_BLOCK = """# Response format
# Return one JSON object containing a concise first-person rationale, one structured action, and your memories after this step:
# {
#   "rationale": "<one-sentence first-person rationale>",
#   "action": { "type": "<action type>", ... },
#   "episodic_memory": "<full updated episodic memory, or null to keep it unchanged>",
#   "preference_memory": "<full updated preference memory, or null to keep it unchanged>"
# }
# The action must match one executable candidate. Output only the JSON object, with no extra text."""


# def memory_instruction(base_instruction: str, *, cross_session: bool,
#                        history_actions, history_images, em_tokens, pm_tokens) -> str:
#     """Turn UserArena's system prompt into the memory version.

#     The original response-format block is replaced by the memory rules plus
#     the new format with ``episodic_memory`` and ``preference_memory`` fields.
#     """
#     if OUTPUT_FORMAT_BLOCK not in base_instruction:
#         raise ValueError("Base system prompt has no recognised response-format block")
#     rules = MEMORY_RULES_BLOCK.format(
#         scope=", kept across this user's visits" if cross_session else "",
#         x=history_actions, x_img=history_images, y=em_tokens, z=pm_tokens,
#     )
#     return base_instruction.replace(
#         OUTPUT_FORMAT_BLOCK, rules + "\n\n" + MEMORY_OUTPUT_FORMAT_BLOCK, 1
#     )

MEMORY_PARTS = ("both", "em", "pm")

WM_RULE = "- Working memory: the interaction history, which keeps your {x} most recent steps with their page states, rationales and actions; the latest {x_img} of them also include their screenshots."
EM_RULE = "- Episodic memory records facts about what happened: items you opened, compared, added to cart or bought, items you rejected and why, and other important decisions. It does not record preferences. Keep it within {y} tokens: rewrite it as a whole, keep the facts most useful for later decisions, and drop stale details."
PM_RULE = "- Preference memory records stable, reusable preferences: liked and disliked attributes, comparison criteria, price range and purchase intent. Update it only when there is clear evidence, such as add-to-cart, buy, or in-depth browsing of a product page. Keep it within {z} tokens."
RULES_FOOTER = "After choosing the action, return {target} in full as it should be after this step, or null to keep it unchanged. Do not update a memory on weak evidence. Text beyond the limit is cut, oldest lines first."

# part -> (JSON field the model writes, attribute name in MemoryState)
FIELDS = {
    "em": ("episodic_memory", "episodic"),
    "pm": ("preference_memory", "preference"),
}


def enabled_parts(parts: str) -> tuple:
    """"both" -> ("em", "pm"); "em" -> ("em",); "pm" -> ("pm",)."""
    if parts not in MEMORY_PARTS:
        raise ValueError(f"memory parts must be one of {MEMORY_PARTS}")
    return ("em", "pm") if parts == "both" else (parts,)


def memory_instruction(base_instruction: str, *, cross_session: bool,
                       history_actions, history_images, em_tokens, pm_tokens,
                       parts: str = "both") -> str:
    """Turn UserArena's system prompt into the memory version.

    The original response-format block is replaced by the memory rules plus
    a response format with one field per enabled memory. With parts="both"
    the text is identical to memory v1.
    """
    if OUTPUT_FORMAT_BLOCK not in base_instruction:
        raise ValueError("Base system prompt has no recognised response-format block")
    enabled = enabled_parts(parts)
    both = len(enabled) == 2

    rules = [
        "# Memory rules",
        "Your context has {} kinds of memory{}.".format(
            "three" if both else "two",
            ", kept across this user's visits" if cross_session else "",
        ),
        WM_RULE.format(x=history_actions, x_img=history_images),
    ]
    if "em" in enabled:
        rules.append(EM_RULE.format(y=em_tokens))
    if "pm" in enabled:
        rules.append(PM_RULE.format(z=pm_tokens))
    target = ("each of episodic and preference memory" if both
              else "episodic memory" if enabled == ("em",) else "preference memory")
    rules.append(RULES_FOOTER.format(target=target))

    fields = [
        '  "rationale": "<one-sentence first-person rationale>"',
        '  "action": { "type": "<action type>", ... }',
    ]
    for part in enabled:
        key, name = FIELDS[part]
        fields.append(f'  "{key}": "<full updated {name} memory, or null to keep it unchanged>"')
    output_format = "\n".join([
        "# Response format",
        "Return one JSON object containing a concise first-person rationale, one structured action, "
        "and your {} after this step:".format("memories" if both else "memory"),
        "{",
        ",\n".join(fields),
        "}",
        "The action must match one executable candidate. Output only the JSON object, with no extra text.",
    ])
    return base_instruction.replace(
        OUTPUT_FORMAT_BLOCK, "\n".join(rules) + "\n\n" + output_format, 1
    )
# ---------------------------------------------------------------------------
# Part 2. Enforcing the token limit
# ---------------------------------------------------------------------------

def clip_to_budget(text: str, budget: int, tokenizer=None) -> Tuple[str, bool]:
    """Return (text within ``budget`` tokens, whether anything was cut).

    The newest content is kept: whole lines are dropped from the front first,
    and a single line that is still too long is cut from its start.
    """
    text = text.strip()
    if count_tokens(text, tokenizer) <= budget:
        return text, False

    # Drop the oldest lines first.
    lines = [line for line in text.splitlines() if line.strip()]
    while len(lines) > 1 and count_tokens("\n".join(lines), tokenizer) > budget:
        lines.pop(0)
    kept = "\n".join(lines)

    # Still too long (one long line): find the latest start that fits.
    if count_tokens(kept, tokenizer) > budget:
        low, high = 0, len(kept)
        while low < high:
            middle = (low + high) // 2
            if count_tokens(kept[middle:], tokenizer) <= budget:
                high = middle
            else:
                low = middle + 1
        if low > 0 and not kept[low - 1].isspace() and " " in kept[low:]:
            low += kept[low:].index(" ")  # do not start in the middle of a word
        kept = kept[low:].strip()
    return kept, True


# ---------------------------------------------------------------------------
# Part 3. Storing the memories between steps
# ---------------------------------------------------------------------------

@dataclass
class MemoryState:
    """EM and PM of one simulated user, plus counters for later analysis."""

    em_tokens: int          # y
    pm_tokens: int          # z
    parts: str = "both"     # "both", "em" or "pm"
    episodic: str = ""
    preference: str = ""
    visit: int = 1          # recorded in traces only; not shown to the model
    counts: dict = field(default_factory=lambda: {
        "episodic_updates": 0, "preference_updates": 0,
        "clipped": 0, "malformed": 0,
    })

    def block(self) -> str:
        """Text placed in the prompt, between the user profile and the history."""
        lines = ["# Memory"]
        if "em" in enabled_parts(self.parts):
            lines += ["## Episodic memory", self.episodic or "Empty."]
        if "pm" in enabled_parts(self.parts):
            lines += ["## Preference memory", self.preference or "Empty."]
        return "\n".join(lines)
        # return "\n".join([
        #     "# Memory",
        #     "## Episodic memory", self.episodic or "Empty.",
        #     "## Preference memory", self.preference or "Empty.",
        # ])

    def commit(self, label: dict, tokenizer=None) -> dict:
        """Save the memory fields of the model's parsed JSON response.

        Call only after the action was executed. ``null`` or a missing field
        keeps the old text; a non-string value is ignored and counted.
        Returns what happened to each field, for the trace.
        """
        report = {}
        # for key, attribute, budget, counter in (
        #     ("episodic_memory", "episodic", self.em_tokens, "episodic_updates"),
        #     ("preference_memory", "preference", self.pm_tokens, "preference_updates"),
        # ):
        settings = {
            "em": ("episodic_memory", "episodic", self.em_tokens, "episodic_updates"),
            "pm": ("preference_memory", "preference", self.pm_tokens, "preference_updates"),
        }
        for part in enabled_parts(self.parts):
            key, attribute, budget, counter = settings[part]
            
            value = label.get(key) if isinstance(label, dict) else None
            if value is None:
                report[key] = "unchanged"
                continue
            if not isinstance(value, str):
                self.counts["malformed"] += 1
                report[key] = "malformed"
                continue
            new_text, clipped = clip_to_budget(value, budget, tokenizer)
            setattr(self, attribute, new_text)
            self.counts[counter] += 1
            self.counts["clipped"] += int(clipped)
            report[key] = "clipped" if clipped else "updated"
        return report

    def snapshot(self) -> dict:
        """Copy of the current memories, written into the trace files."""
        return {
            "visit": self.visit,
            "episodic_memory": self.episodic,
            "preference_memory": self.preference,
            "counts": dict(self.counts),
        }