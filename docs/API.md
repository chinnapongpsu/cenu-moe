# HTTP API

`cenu-moe serve` implements the subset of the OpenAI API that chat clients need. It handles one
request at a time; others wait in line.

## `POST /v1/chat/completions`

Request fields:

| Field | Type | Notes |
|---|---|---|
| `messages` | array | Required. `{"role": "system"\|"user"\|"assistant", "content": string}`. `content` may also be an array of `{"type": "text", "text": ...}` parts |
| `stream` | bool | `true` sends Server-Sent Events chunks (`chat.completion.chunk`), ending with `data: [DONE]` |
| `max_tokens` / `max_completion_tokens` | int | Default: `--max-tokens` |
| `temperature` | number | `0` = greedy. Default: `--temperature` |
| `top_p` | number | Default: `--top-p` |
| `top_k` | int | Default: `--top-k` (extension; not in the OpenAI spec) |
| `model` | string | Accepted and ignored. One model is served |

The response follows the OpenAI shape (`id`, `object`, `created`, `model`, `choices[0].message`,
`finish_reason`, `usage`). `finish_reason` is `"stop"` or `"length"`.

**Prefix reuse.** If a request's messages extend the previous conversation (the same history plus new
turns), only the new tokens are processed and the stored state is reused. Any other request starts a
new conversation.

Example:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "What is 17 times 23?"}
  ],
  "stream": true, "temperature": 0
}'
```

Sending a long document from a file:

```bash
python3 - long.txt > req.json <<'EOF'
import json, sys
text = open(sys.argv[1]).read()
print(json.dumps({"messages": [{"role": "user", "content": text + "\n\nSummarize the document above."}],
                  "max_tokens": 300}))
EOF
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d @req.json
```

## `GET /v1/models`

Lists the served model: its id is the checkpoint directory name, or `--name`. The entry includes
`max_model_len` (`--context`).

## `GET /health`

Returns `200 OK` with `{"status": "ready", "model", "mode": "full"|"stream", "cache_gb", "cached_gb"}` once the model is loaded.

## CORS

Every response sets `Access-Control-Allow-Origin: *`, and `OPTIONS` preflight requests are answered,
so browser-based clients work. The server binds to `127.0.0.1` by default. Bind to another address
with `--host` only on a network you trust: there is no authentication.
