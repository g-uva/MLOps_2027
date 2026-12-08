import argparse, asyncio, json, urllib.request

def post_json(url, payload):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)

async def process_records(records, base_url, model, task='generate', concurrency=4, mode='no_think'):
    semaphore = asyncio.Semaphore(concurrency)
    async def one(record):
        async with semaphore:
            if task == 'embed':
                payload = {'model': model, 'input': record['text']}
                result = await asyncio.to_thread(post_json, base_url + '/embeddings', payload)
                return {'id': record['id'], 'embedding': result['data'][0]['embedding']}
            instruction = 'Extract only histopathological findings explicitly stated in the report. Do not invent findings. '
            payload = {'model': model, 'messages': [{'role': 'user', 'content': instruction + record['text'] + '\n/' + mode}], 'max_tokens': 256,
                       'temperature': 0.7 if mode == 'no_think' else 0.6, 'top_p': 0.8 if mode == 'no_think' else 0.95,
                       'extra_body_placeholder': None}
            payload.pop('extra_body_placeholder')
            result = await asyncio.to_thread(post_json, base_url + '/chat/completions', payload)
            return {'id': record['id'], 'text': result['choices'][0]['message']['content']}
    return await asyncio.gather(*(one(record) for record in records))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--model', required=True)
    parser.add_argument('--task', choices=['generate', 'embed'], default='generate')
    parser.add_argument('--mode', choices=['think', 'no_think'], default='no_think')
    parser.add_argument('--concurrency', type=int, default=4)
    args = parser.parse_args()
    with open(args.input) as f: records = [json.loads(line) for line in f if line.strip()]
    results = asyncio.run(process_records(records, f'http://127.0.0.1:{args.port}/v1', args.model, args.task, args.concurrency, args.mode))
    with open(args.output, 'w') as f:
        for result in results: f.write(json.dumps(result) + '\n')
