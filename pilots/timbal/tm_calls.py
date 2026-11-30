#!/usr/bin/env python3
"""Taskmaster-1's spoken two-person dialogs (woz-dialogs.json) of one domain, as try_bell.py's JSONL: one call a line,
consecutive lines of one speaker joined into one turn, USER as caller, ASSISTANT as agent, in the file's order.

Taskmaster-1 (Google Research), CC BY 4.0: https://github.com/google-research-datasets/Taskmaster
  python3 tm_calls.py woz-dialogs.json pizza > tm_pizza.jsonl
"""
import json
import sys

src, domain = sys.argv[1], sys.argv[2]
for d in json.load(open(src)):
    if not d["instruction_id"].startswith(domain + "-"):
        continue
    turns = []
    for u in d["utterances"]:
        who = "caller" if u["speaker"] == "USER" else "agent"
        text = u["text"].strip()
        if not text:
            continue
        if turns and turns[-1]["speaker"] == who:
            turns[-1]["text"] += " " + text
        else:
            turns.append({"speaker": who, "text": text})
    print(json.dumps({"call_id": d["conversation_id"], "turns": turns}))
