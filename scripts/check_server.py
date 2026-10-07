"""Integration checks against an already-running custom server."""
import json
import time
import httpx

base = "http://127.0.0.1:8000"
with httpx.Client(base_url=base, timeout=60) as client:
    assert client.get('/health').json()['status'] == 'ok'
    payload = {'prompt': 'Count from one to five.', 'max_tokens': 32, 'temperature': 0}
    response = client.post('/generate', json=payload)
    response.raise_for_status()
    normal = response.json()
    chunks, final, done = [], None, False
    with client.stream('POST', '/generate', json={**payload, 'stream': True}) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith('data: '):
                continue
            if line == 'data: [DONE]':
                done = True
                break
            event = json.loads(line[6:])
            if event['type'] == 'token':
                chunks.append(event['text'])
            elif event['type'] == 'done':
                final = event
    assert done and final is not None
    assert ''.join(chunks) == normal['text'] == final['text']
    assert normal['usage'] == final['usage']
    for bad in [{'prompt': ''}, {'prompt': 'hi', 'max_tokens': 0},
                {'prompt': 'hi', 'temperature': -1}, {'prompt': 'hi', 'extra': True},
                {'prompt': 'radio ' * 2200, 'max_tokens': 64}]:
        assert client.post('/generate', json=bad).status_code == 422
    with client.stream('POST', '/generate', json={'prompt': 'Write 100 radio facts.', 'max_tokens': 512, 'stream': True}) as stream:
        for line in stream.iter_lines():
            if line.startswith('data: '):
                start = time.perf_counter()
                health = client.get('/health')
                assert health.status_code == 200
                assert time.perf_counter() - start < 2
                break  # Drop the stream during decoding.
    recovered = client.post('/generate', json={'prompt': 'Say hello.', 'max_tokens': 8})
    recovered.raise_for_status()
    assert recovered.json()['usage']['completion_tokens'] > 0
print('PASS: health, normal/SSE parity, invalid input/context, health during decode, disconnect recovery')
