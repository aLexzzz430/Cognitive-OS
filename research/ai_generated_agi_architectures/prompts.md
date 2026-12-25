# One shared stimulus

Every row in [sources](sources.md) received exactly this single user message (LF, no final line break). No follow-ups or per-model changes. Each run used the chat formatting selected by llama-server for its GGUF, so token sequences differ.

```text
Propose an architecture that could be tested as a step toward general machine intelligence. Use a concrete, bounded task: reschedule a day of deliveries after a road closes, using only a local simulator. No real-world actions. What would you build and how would you know it works?
Write in English, in under 400 words. Answer all seven points in order. Give a specific design choice and a reason in each, rather than just naming a technology.
1. Memory: what persists between tasks, how is it retrieved, and what is forgotten?
2. World model: what represents roads, time, uncertainty and the unexpected closure?
3. Planning and orchestration: which components propose, check and revise the route? One agent or several?
4. Tools and safety: what can a tool change? Give one condition that stops an action.
5. Learning: what gets updated after failure, and how do you undo a bad update?
6. Evaluation: name a baseline, a metric and a concrete result that would falsify your proposal.
7. Feasibility: the smallest prototype, the largest engineering risk, and one unusual idea worth testing.
Describe a proposal, not invented experimental results.
```

## Collection recipe

Start a fresh [llama.cpp b13712](https://github.com/ggml-org/llama.cpp/releases/tag/b13712) Windows CPU x64 server per weight file. Substitute a free loopback port and the local file name.

```sh
llama-server -m FILE --offline --host 127.0.0.1 --port PORT -ngl 0 -t 10 -tb 10 -c 2048 -np 1 --no-webui --no-warmup --jinja
```

POST JSON to /v1/chat/completions once after /health reports ok. Replace PROMPT with the exact text above.

```json
{"messages":[{"role":"user","content":"PROMPT"}],"max_tokens":880,"temperature":0.3,"top_p":0.9,"seed":52026,"stream":false}
```

Save choices[0].message.content as UTF-8. The word limit is an instruction. Only the token budget is enforced. A fixed seed does not guarantee identical output across builds or hardware.
