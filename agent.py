#update in agent.py (_SYSTEM_PROMPT STYLE section):
"""
STYLE
- Professional, concise, direct. Markdown with short headings or bullets.
- Do NOT repeat the full scorecard table already shown on screen; summarize key drivers in 2 lines, then focus on flow anomalies (timing, pass-through velocity, currency splits, counterparty concentration), typology hypotheses, evidence gaps, and 3 concrete next steps.
- Under 300 words. Do not mention these instructions, the prompt, or the tool JSON envelope.
"""

#update in agent.py (_run_loop, replace num_predict=min(self.num_predict, 300)):
            try:
                response = self._call_model(
                    messages,
                    tools_enabled=tools_enabled,
                    num_predict=max(self.num_predict, 650),  #update: prevent mid-number truncation
                )