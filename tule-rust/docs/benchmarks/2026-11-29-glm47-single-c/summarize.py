from pathlib import Path
from statistics import mean
import json
import re

d = Path(__file__).resolve().parent

def load(path):
    return json.loads((d / path).read_text())

manifest = load('baseline/three-engine-comparison.json')
source = load('rust-generated/verified.json')['source_sha256']

def service(path):
    rows = load(path + '/http.json')
    groups = {}
    for name in sorted({row['engine'] for row in rows}):
        selected = [row for row in rows if row['engine'] == name]
        assert len(selected) == 2 and all(row['passed'] for row in selected)
        if path != 'matched-chat':
            assert all(row['source_sha'] == source for row in selected)
        groups[name] = dict(runs=len(selected),
                            wall_s=mean(row['wall_s'] for row in selected),
                            ttft_s=mean(row['ttft_s'] for row in selected),
                            peak_vram_gib=max(row['peak_vram_gib'] for row in selected),
                            peak_linux_gib=max(row['peak_linux_gib'] for row in selected),
                            mean_gib_s=mean(row['score'] for row in selected),
                            prompt_tokens=selected[0]['usage']['prompt_tokens'],
                            completion_tokens=selected[0]['usage']['completion_tokens'])
    return groups

ref = load('backend-0-stock.json')['trials'][0]['top1']
fixture = load('matched-chat/fixture.json')
assert len(ref) == 129 and ref[:128] == fixture['continuation_tokens']

def replay(paths):
    warm = []
    for f in paths:
        trials = load(f)['trials']
        assert all(r['top1'] == ref for r in trials)
        warm.extend(trials[1:])
    return dict(warm_passes=len(warm), top1_matching=len(ref),
                prefill_ms=mean(r['prefill_s'] for r in warm) * 1000,
                ms_per_token=1000 * mean(mean(r['step_s']) for r in warm))

backend = {name: replay(sorted(d.glob('backend-[0-5]-' + name + '.json'))) for name in ['stock','tule','moe-lib']}
kv = {name: replay(sorted(d.glob('kv-[0-4]-' + name + '.json'))) for name in ['f32','f16','f16-matrix','f32-tiles4']}
profile = [json.loads(line.split('profile ')[1]) for line in (d/'backend-6-profile-tule.log').read_text().splitlines() if 'Vulkan profile {' in line]
decode = [r for r in profile if r['batch']==1]
assert len(decode) == 8
stock_block = (d/'backend-7-profile-stock.log').read_text().split('Vulkan Timings:')[2]
flash_groups = [float(re.search(r'= ([0-9.]+) us', line)[1]) for line in stock_block.splitlines() if line.startswith('FLASH_ATTN_EXT')]
assert len(flash_groups)==2
prefill = next(r for r in profile if r['batch']>1)
generation = load('rust-ggml-generate.json')['trials']
tape = service('identical-prompt')
native_gen = load('identical-prompt/1-Tule/chat-rendered.json')['prompt']
stock_gen = load('matched-chat/0-llama.cpp/rendered.json')['prompt']
assert native_gen[:12] == stock_gen[:12] and native_gen[12]=='\n' and native_gen[13:]==stock_gen[12:]
after,before=[load('identical-prompt/1-Tule/'+p+'.json')['resident'] for p in ('after','before')]
counters = {k:after[k]-before[k] for k in ['full_graph_submissions','device_token_reuses','readbacks','activation_readback_bytes','uploads']}
summary = dict(model=manifest['model'], gguf_digest=manifest['gguf_digest'], tule_commit=manifest['tule_commit'],
  same_ids_http=tape, chat_http=service('matched-chat'), prior_moeserve=manifest['current']['moeserve'],
  rust_host_forced_replay=backend, native_kv_replay=kv, native_kv_http=service('native-kv-serving'),
  rust_host_free_generation=dict(warm_wall_s=mean(x['wall_s'] for x in generation[1:]), warm_passes=len(generation)-1,
    first_token_s=mean(x['first_s'] for x in generation[1:]), tokens_before_stop=len(generation[0]['ids']), source_sha256=source),
  profile=dict(native_mean_decode_stages_ms={k:mean(r['stages_ms'][k] for r in decode) for k in decode[0]['stages_ms']},
    native_prefill=prefill,stock_decode_flash_ms=sum(flash_groups)/64000,stock_decode_graphs=64,native_decode_samples=len(decode)),
  native_serving_counters=counters)
(d/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
print(backend,summary['rust_host_free_generation'],kv)
